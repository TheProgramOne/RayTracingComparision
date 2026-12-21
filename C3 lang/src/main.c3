module raytracer;

import std::io;
import std::io::file;
import std::math;
import std::time;
import std::core::string;
import std::core::mem;
import libc;


// ---------------------------------------------------------------------
// Vec3 & math helpers
// ---------------------------------------------------------------------

struct Vec3 {
    double x;
    double y;
    double z;
}

fn Vec3 vec3_add(Vec3 a, Vec3 b) @inline => { a.x + b.x, a.y + b.y, a.z + b.z };
fn Vec3 vec3_sub(Vec3 a, Vec3 b) @inline => { a.x - b.x, a.y - b.y, a.z - b.z };
fn Vec3 vec3_mul(Vec3 a, double t) @inline => { a.x * t, a.y * t, a.z * t };
fn Vec3 vec3_div(Vec3 a, double t) @inline => vec3_mul(a, 1.0 / t);
fn Vec3 vec3_mul_vec(Vec3 a, Vec3 b) @inline => { a.x * b.x, a.y * b.y, a.z * b.z };
fn Vec3 vec3_neg(Vec3 a) @inline => { -a.x, -a.y, -a.z };

fn double vec3_dot(Vec3 a, Vec3 b) @inline => a.x * b.x + a.y * b.y + a.z * b.z;
fn Vec3 vec3_cross(Vec3 a, Vec3 b) @inline => {
    a.y * b.z - a.z * b.y,
    a.z * b.x - a.x * b.z,
    a.x * b.y - a.y * b.x
};

fn double vec3_length_squared(Vec3 a) @inline => vec3_dot(a, a);
fn double vec3_length(Vec3 a) @inline => math::sqrt(vec3_length_squared(a));
fn Vec3 vec3_unit(Vec3 a) @inline => vec3_div(a, vec3_length(a));

fn bool vec3_near_zero(Vec3 a) @inline {
    const double S = 1e-8;
    return math::abs(a.x) < S && math::abs(a.y) < S && math::abs(a.z) < S;
}

fn Vec3 vec3_reflect(Vec3 v, Vec3 n) @inline {
    return vec3_sub(v, vec3_mul(n, 2.0 * vec3_dot(v, n)));
}

fn Vec3 vec3_refract(Vec3 uv, Vec3 n, double etai_over_etat) @inline {
    double cos_theta = math::min(vec3_dot(vec3_neg(uv), n), 1.0);
    Vec3 r_out_perp = vec3_mul(vec3_add(uv, vec3_mul(n, cos_theta)), etai_over_etat);
    Vec3 r_out_parallel = vec3_mul(n, -math::sqrt(math::abs(1.0 - vec3_length_squared(r_out_perp))));
    return vec3_add(r_out_perp, r_out_parallel);
}

// ---------------------------------------------------------------------
// PRNG (returns double in [0, 1))
// ---------------------------------------------------------------------

ulong rng_state = 0x123456789ABCDEF0;

fn double random_double() @inline {
    // Fast xorshift64
    ulong x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return (double)(x >> 11) * (1.0 / 9007199254740992.0);
}


// Note: The original C snippet relies on external Vec3, random_double(),
// and scene_data.h definitions. Adjust these imports/types to match yours.

// ---------------------------------------------------------------------
// Random helpers
// ---------------------------------------------------------------------

fn double random_double_range(double lo, double hi) @inline {
    return lo + (hi - lo) * random_double();
}

fn Vec3 random_vec(double lo, double hi) @inline {
    return {
        random_double_range(lo, hi),
        random_double_range(lo, hi),
        random_double_range(lo, hi)
    };
}

fn Vec3 random_in_unit_sphere() @inline {
    while (true) {
        Vec3 p = random_vec(-1.0, 1.0);
        if (vec3_length_squared(p) < 1.0) return p;
    }
}

fn Vec3 random_unit_vector() @inline {
    return vec3_unit(random_in_unit_sphere());
}

fn Vec3 random_in_unit_disk() @inline {
    while (true) {
        Vec3 p = { random_double_range(-1, 1), random_double_range(-1, 1), 0.0 };
        if (vec3_length_squared(p) < 1.0) return p;
    }
}

// ---------------------------------------------------------------------
// Ray
// ---------------------------------------------------------------------

struct Ray {
    Vec3 origin;
    Vec3 direction;
}

fn Vec3 Ray.at(&self, double t) @inline {
    return vec3_add(self.origin, vec3_mul(self.direction, t));
}

// ---------------------------------------------------------------------
// Materials -- flat tagged struct
// ---------------------------------------------------------------------

enum MatType {
    MAT_LAMBERTIAN,
    MAT_METAL,
    MAT_DIELECTRIC,
    MAT_CHECKER
}

struct Material {
    MatType type;
    Vec3 albedo;     // lambertian, metal
    double fuzz;     // metal
    double ref_idx;  // dielectric
    Vec3 odd;        // checker
    Vec3 even;       // checker
    double scale;    // checker
}

struct HitRecord {
    Vec3 p;
    Vec3 normal;
    double t;
    bool front_face;
    Material* material;
}

fn double reflectance(double cosine, double ref_idx) {
    double r0 = (1.0 - ref_idx) / (1.0 + ref_idx);
    r0 = r0 * r0;
    return r0 + (1.0 - r0) * math::pow(1.0 - cosine, 5.0);
}

// Returns true if the ray scatters, false if absorbed. Fills attenuation/scattered.
fn bool Material.scatter(&self, Ray r_in, HitRecord* rec,
                         Vec3* attenuation, Ray* scattered) {
    switch (self.type) {
        case MAT_LAMBERTIAN:
            Vec3 dir = vec3_add(rec.normal, random_unit_vector());
            if (vec3_near_zero(dir)) dir = rec.normal;
            *attenuation = self.albedo;
            *scattered = { rec.p, dir };
            return true;

        case MAT_METAL:
            Vec3 reflected = vec3_reflect(vec3_unit(r_in.direction), rec.normal);
            reflected = vec3_add(reflected, vec3_mul(random_in_unit_sphere(), self.fuzz));
            *attenuation = self.albedo;
            *scattered = { rec.p, reflected };
            return vec3_dot(scattered.direction, rec.normal) > 0.0;

        case MAT_DIELECTRIC:
            *attenuation = { 1.0, 1.0, 1.0 };
            double refraction_ratio = rec.front_face ? (1.0 / self.ref_idx) : self.ref_idx;

            Vec3 unit_dir = vec3_unit(r_in.direction);
            double cos_theta = math::min(vec3_dot(vec3_neg(unit_dir), rec.normal), 1.0);
            double sin_theta = math::sqrt(1.0 - cos_theta * cos_theta);

            bool cannot_refract = refraction_ratio * sin_theta > 1.0;
            Vec3 direction;
            if (cannot_refract || reflectance(cos_theta, refraction_ratio) > random_double()) {
                direction = vec3_reflect(unit_dir, rec.normal);
            } else {
                direction = vec3_refract(unit_dir, rec.normal, refraction_ratio);
            }
            *scattered = { rec.p, direction };
            return true;

        case MAT_CHECKER:
            double s = self.scale;
            double sines = math::sin(s * rec.p.x) * math::sin(s * rec.p.y) * math::sin(s * rec.p.z);
            Vec3 dir = vec3_add(rec.normal, random_unit_vector());
            if (vec3_near_zero(dir)) dir = rec.normal;
            *attenuation = (sines < 0.0) ? self.odd : self.even;
            *scattered = { rec.p, dir };
            return true;
    }

}

// ---------------------------------------------------------------------
// Sphere
// ---------------------------------------------------------------------

struct Sphere {
    Vec3 center;
    double radius;
    Material material;
}

fn bool Sphere.hit(&self, Ray r, double t_min, double t_max, HitRecord* rec) {
    Vec3 oc = vec3_sub(r.origin, self.center);
    double a = vec3_length_squared(r.direction);
    double half_b = vec3_dot(oc, r.direction);
    double c = vec3_length_squared(oc) - self.radius * self.radius;
    double discriminant = half_b * half_b - a * c;
    if (discriminant < 0.0) return false;
    double sqrtd = math::sqrt(discriminant);

    double root = (-half_b - sqrtd) / a;
    if (root < t_min || root > t_max) {
        root = (-half_b + sqrtd) / a;
        if (root < t_min || root > t_max) return false;
    }

    rec.t = root;
    rec.p = r.at(root);
    Vec3 outward_normal = vec3_div(vec3_sub(rec.p, self.center), self.radius);
    rec.front_face = vec3_dot(r.direction, outward_normal) < 0.0;
    rec.normal = rec.front_face ? outward_normal : vec3_neg(outward_normal);
    rec.material = &self.material;
    return true;
}

fn bool hit_world(Sphere[] spheres, Ray r, double t_min, double t_max, HitRecord* rec) {
    HitRecord temp;
    bool hit_anything = false;
    double closest = t_max;
    foreach (&s : spheres) {
        if (s.hit(r, t_min, closest, &temp)) {
            hit_anything = true;
            closest = temp.t;
            *rec = temp;
        }
    }
    return hit_anything;
}

// ---------------------------------------------------------------------
// Camera (thin-lens model)
// ---------------------------------------------------------------------

struct Camera {
    Vec3 origin;
    Vec3 lower_left;
    Vec3 horizontal;
    Vec3 vertical;
    Vec3 u;
    Vec3 v;
    Vec3 w;
    double lens_radius;
}

fn Camera camera_init(Vec3 lookfrom, Vec3 lookat, Vec3 vup, double vfov,
                      double aspect_ratio, double aperture, double focus_dist) {
    double theta = vfov * math::PI / 180.0;
    double h = math::tan(theta / 2.0);
    double viewport_height = 2.0 * h;
    double viewport_width = aspect_ratio * viewport_height;

    Camera cam;
    cam.w = vec3_unit(vec3_sub(lookfrom, lookat));
    cam.u = vec3_unit(vec3_cross(vup, cam.w));
    cam.v = vec3_cross(cam.w, cam.u);

    cam.origin = lookfrom;
    cam.horizontal = vec3_mul(cam.u, viewport_width * focus_dist);
    cam.vertical = vec3_mul(cam.v, viewport_height * focus_dist);
    cam.lower_left = vec3_sub(
        vec3_sub(
            vec3_sub(cam.origin, vec3_div(cam.horizontal, 2.0)),
            vec3_div(cam.vertical, 2.0)
        ),
        vec3_mul(cam.w, focus_dist)
    );
    cam.lens_radius = aperture / 2.0;
    return cam;
}

fn Ray Camera.get_ray(&self, double s, double t) {
    Vec3 rd = vec3_mul(random_in_unit_disk(), self.lens_radius);
    Vec3 offset = vec3_add(vec3_mul(self.u, rd.x), vec3_mul(self.v, rd.y));
    Vec3 origin = vec3_add(self.origin, offset);
    Vec3 direction = vec3_sub(
        vec3_sub(
            vec3_add(
                vec3_add(self.lower_left, vec3_mul(self.horizontal, s)),
                vec3_mul(self.vertical, t)
            ),
            self.origin
        ),
        offset
    );
    return { origin, direction };
}

// ---------------------------------------------------------------------
// Scene -- hardcoded, compiled directly into the binary
// ---------------------------------------------------------------------
// Place your converted scene_data constants here (CAM_LOOKFROM,
// SCENE_SPHERES, etc.) or in a separate .c3 file in the same module.

// ---------------------------------------------------------------------
// Shading
// ---------------------------------------------------------------------

fn Vec3 sky_color(Ray r) {
    Vec3 unit_dir = vec3_unit(r.direction);
    double t = 0.5 * (unit_dir.y + 1.0);
    return vec3_add(
        vec3_mul({ 1.0, 1.0, 1.0 }, 1.0 - t),
        vec3_mul({ 0.5, 0.7, 1.0 }, t)
    );
}

fn Vec3 ray_color(Ray r, Sphere[] spheres, int depth) {
    if (depth <= 0) return { 0.0, 0.0, 0.0 };

    HitRecord rec;
if (hit_world(spheres, r, 0.001, 1e30, &rec)) {
    Vec3 attenuation;
        Ray scattered;
        if (rec.material.scatter(r, &rec, &attenuation, &scattered)) {
            return vec3_mul_vec(attenuation, ray_color(scattered, spheres, depth - 1));
        }
        return { 0.0, 0.0, 0.0 };
    }
    return sky_color(r);
}

// ---------------------------------------------------------------------
// Main render
// ---------------------------------------------------------------------

fn double now_seconds() {
    // Using monotonic clock via libc or std::time
    return (double)time::now().to_seconds();
}

fn void render(int width, int height, int samples_per_pixel, int max_depth, String out_path) {
    double t0 = now_seconds();

    double aspect_ratio = (double)width / (double)height;
    Camera cam = camera_init(
        CAM_LOOKFROM, CAM_LOOKAT, CAM_VUP, CAM_VFOV,
        aspect_ratio, CAM_APERTURE, CAM_FOCUS_DIST
    );
    Sphere[] spheres = &SCENE_SPHERES;

    double t1 = now_seconds();

    // Buffer the whole image in memory
    char*[] rows = mem::new_array(char*, height);
    defer free(rows);

  usz max_row_len = (usz)width * 12 + 16;

  int row_idx = 0;
      for (int j = height - 1; j >= 0; j--) {
char* row = mem::malloc((sz)max_row_len);
          usz pos = 0;
        for (int i = 0; i < width; i++) {
            Vec3 color = { 0.0, 0.0, 0.0 };
            for (int s = 0; s < samples_per_pixel; s++) {
                double su = ((double)i + random_double()) / (double)(width - 1);
                double sv = ((double)j + random_double()) / (double)(height - 1);
                Ray r = cam.get_ray(su, sv);
                color = vec3_add(color, ray_color(r, spheres, max_depth));
            }

            double scale = 1.0 / (double)samples_per_pixel;
            double r_ = math::sqrt(color.x * scale);
            double g_ = math::sqrt(color.y * scale);
            double b_ = math::sqrt(color.z * scale);

            int ir = (int)(256.0 * math::min(math::max(r_, 0.0), 0.999));
            int ig = (int)(256.0 * math::min(math::max(g_, 0.0), 0.999));
            int ib = (int)(256.0 * math::min(math::max(b_, 0.0), 0.999));

            ZString fmt = (i == 0) ? "%d %d %d" : " %d %d %d";
            pos += (usz)libc::sprintf(row + pos, fmt, ir, ig, ib);
        }
        rows[row_idx++] = row;
        io::eprintf("\rScanlines remaining: %4d ", j);
    }

    double t2 = now_seconds();

    File f = file::open(out_path, "w")!!;
    defer (void)f.close();

    io::fprintf(&f, "P3\n%d %d\n255\n", width, height)!!;
    for (int k = 0; k < height; k++) {
 libc::fputs((ZString)rows[k], f.file);
        libc::fputc('\n', f.file);
        free(rows[k]);
    }

    double t3 = now_seconds();

    io::eprintf("\nDone.\n");
    io::printfn("scene_setup_seconds: %.4f", t1 - t0);
    io::printfn("render_seconds:      %.4f", t2 - t1);
    io::printfn("file_write_seconds:  %.4f", t3 - t2);
    io::printfn("total_seconds:       %.4f", t3 - t0);
}

// ---------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------

fn int main(String[] args) {
    int width = 400;
    int height = 225;
    int samples = 20;
    int depth = 20;
    String out = "render.ppm";

    for (usz i = 1; i + 1 < args.len; i += 2) {
        switch (args[i]) {
            case "--width":   width   = args[i + 1].to_int()!!;
            case "--height":  height  = args[i + 1].to_int()!!;
            case "--samples": samples = args[i + 1].to_int()!!;
            case "--depth":   depth   = args[i + 1].to_int()!!;
            case "--out":     out     = args[i + 1];
        }
    }

    render(width, height, samples, depth, out);
    return 0;
}
