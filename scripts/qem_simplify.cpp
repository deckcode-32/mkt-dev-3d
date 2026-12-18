// Fast Quadric Error Metrics (Garland-Heckbert / Sven Forstmann) Mesh Simplifier
// Specialized for extracting and optimizing the peeking 3D character from a Tripo3D .3mf XML model:
// - Streams vertices/triangles directly from 3D/3dmodel.model (~5M tris in <2s)
// - Separates connected components into 3 semantic groups: body, qmarks (?), and sweat drops
// - Simplifies each group to target triangle count with front-detail weighting & normal-flip guards
// - Transforms from Z-up/-Y-front to Three.js Y-up/+Z-front with Y=0 aligned at finger grip edge
// - Writes compact binary output for optimize_peeker_mesh.py

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

struct Vec3 {
    double x, y, z;
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
};

static inline double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static inline double length(const Vec3& a) { return std::sqrt(dot(a, a)); }
static inline Vec3 normalize(const Vec3& a) {
    double l = length(a);
    return l > 1e-15 ? Vec3{a.x / l, a.y / l, a.z / l} : Vec3{0, 0, 1};
}

struct SymMat {
    double m[10] = {0};
    SymMat() = default;
    SymMat(double a, double b, double c, double d) {
        m[0] = a * a; m[1] = a * b; m[2] = a * c; m[3] = a * d;
        m[4] = b * b; m[5] = b * c; m[6] = b * d;
        m[7] = c * c; m[8] = c * d;
        m[9] = d * d;
    }
    SymMat operator+(const SymMat& n) const {
        SymMat r;
        for (int i = 0; i < 10; ++i) r.m[i] = m[i] + n.m[i];
        return r;
    }
    SymMat& operator+=(const SymMat& n) {
        for (int i = 0; i < 10; ++i) m[i] += n.m[i];
        return *this;
    }
    SymMat operator*(double s) const {
        SymMat r;
        for (int i = 0; i < 10; ++i) r.m[i] = m[i] * s;
        return r;
    }
    double det(int a11, int a12, int a13,
               int a21, int a22, int a23,
               int a31, int a32, int a33) const {
        return m[a11] * m[a22] * m[a33] + m[a13] * m[a21] * m[a32] + m[a12] * m[a23] * m[a31]
             - m[a13] * m[a22] * m[a31] - m[a11] * m[a23] * m[a32] - m[a12] * m[a21] * m[a33];
    }
    double eval(const Vec3& p) const {
        double x = p.x, y = p.y, z = p.z;
        return m[0]*x*x + 2*m[1]*x*y + 2*m[2]*x*z + 2*m[3]*x
             + m[4]*y*y + 2*m[5]*y*z + 2*m[6]*y
             + m[7]*z*z + 2*m[8]*z + m[9];
    }
};

struct QVertex {
    Vec3 p;
    int tstart = 0, tcount = 0;
    SymMat q;
    int border = 0;
};

struct QTri {
    int v[3];
    double err[4] = {0, 0, 0, 0};
    int deleted = 0;
    int dirty = 0;
    Vec3 n = {0, 0, 1};
};

struct Ref { int tid, tvertex; };

struct Simplifier {
    std::vector<QVertex> vertices;
    std::vector<QTri> triangles;
    std::vector<Ref> refs;

    double calculate_error(int id_v1, int id_v2, Vec3& p_result) const {
        SymMat q = vertices[id_v1].q + vertices[id_v2].q;
        bool border = (vertices[id_v1].border && vertices[id_v2].border);
        double det = q.det(0, 1, 2, 1, 4, 5, 2, 5, 7);
        if (std::fabs(det) > 1e-12 && !border) {
            p_result.x = -q.det(1, 2, 3, 4, 5, 6, 5, 7, 8) / det;
            p_result.y =  q.det(0, 2, 3, 1, 5, 6, 2, 7, 8) / det;
            p_result.z = -q.det(0, 1, 3, 1, 4, 6, 2, 5, 8) / det;
            double e = q.eval(p_result);
            // Guard against ill-conditioned spikes jumping far from the edge
            Vec3 mid = (vertices[id_v1].p + vertices[id_v2].p) * 0.5;
            double elen = length(vertices[id_v1].p - vertices[id_v2].p);
            if (std::isfinite(e) && length(p_result - mid) <= std::max(elen * 1.5, 0.5)) {
                return std::max(0.0, e);
            }
        }
        Vec3 p1 = vertices[id_v1].p;
        Vec3 p2 = vertices[id_v2].p;
        Vec3 p3 = (p1 + p2) * 0.5;
        double e1 = std::max(0.0, q.eval(p1));
        double e2 = std::max(0.0, q.eval(p2));
        double e3 = std::max(0.0, q.eval(p3));
        double em = std::min({e1, e2, e3});
        if (em == e1) p_result = p1;
        else if (em == e2) p_result = p2;
        else p_result = p3;
        return em;
    }

    void update_mesh(int iteration) {
        if (iteration > 0) {
            int dst = 0;
            for (size_t i = 0; i < triangles.size(); ++i) {
                if (!triangles[i].deleted) triangles[dst++] = triangles[i];
            }
            triangles.resize(dst);
        }

        for (auto& v : vertices) { v.tstart = 0; v.tcount = 0; }
        for (const auto& t : triangles) {
            for (int j = 0; j < 3; ++j) vertices[t.v[j]].tcount++;
        }
        int tstart = 0;
        for (auto& v : vertices) { v.tstart = tstart; tstart += v.tcount; v.tcount = 0; }
        refs.resize(triangles.size() * 3);
        for (size_t i = 0; i < triangles.size(); ++i) {
            const auto& t = triangles[i];
            for (int j = 0; j < 3; ++j) {
                auto& v = vertices[t.v[j]];
                refs[v.tstart + v.tcount] = {(int)i, j};
                v.tcount++;
            }
        }

        if (iteration == 0) {
            // Detect borders
            std::vector<int> vcount, vids;
            for (auto& v : vertices) v.border = 0;
            for (size_t i = 0; i < vertices.size(); ++i) {
                const auto& v = vertices[i];
                vcount.clear(); vids.clear();
                for (int j = 0; j < v.tcount; ++j) {
                    const auto& t = triangles[refs[v.tstart + j].tid];
                    for (int k = 0; k < 3; ++k) {
                        int id = t.v[k];
                        int ofs = 0;
                        while (ofs < (int)vids.size() && vids[ofs] != id) ofs++;
                        if (ofs == (int)vids.size()) { vids.push_back(id); vcount.push_back(1); }
                        else vcount[ofs]++;
                    }
                }
                for (size_t j = 0; j < vids.size(); ++j) {
                    if (vcount[j] == 1) vertices[vids[j]].border = 1;
                }
            }

            // Initialize quadrics with strong front-face weighting (Z_front > 0 in Y-up coords!)
            for (auto& v : vertices) v.q = SymMat();
            for (auto& t : triangles) {
                Vec3 p0 = vertices[t.v[0]].p;
                Vec3 p1 = vertices[t.v[1]].p;
                Vec3 p2 = vertices[t.v[2]].p;
                Vec3 c = cross(p1 - p0, p2 - p0);
                double area2 = length(c);
                Vec3 n = area2 > 1e-15 ? (c * (1.0 / area2)) : Vec3{0, 0, 1};
                t.n = n;
                double d = -dot(n, p0);
                // Prioritize front-facing details (+Z faces camera in Y-up) and hands/face area!
                double w = (n.z > -0.15) ? 3.2 : 0.45;
                // Extra weight on face & fingers region so features stay super sharp
                double cy = (p0.y + p1.y + p2.y) / 3.0;
                if (n.z > 0.0 && (cy < 26.0 || (cy > 52.0 && cy < 118.0))) w *= 1.65;
                SymMat q = SymMat(n.x, n.y, n.z, d) * w;
                for (int j = 0; j < 3; ++j) vertices[t.v[j]].q += q;
            }
            for (auto& t : triangles) {
                Vec3 p;
                for (int j = 0; j < 3; ++j) t.err[j] = calculate_error(t.v[j], t.v[(j + 1) % 3], p);
                t.err[3] = std::min({t.err[0], t.err[1], t.err[2]});
            }
        }
    }

    bool flipped(const Vec3& p, int i1, const QVertex& v0, std::vector<int>& deleted) const {
        for (int k = 0; k < v0.tcount; ++k) {
            const auto& r = refs[v0.tstart + k];
            const auto& t = triangles[r.tid];
            if (t.deleted) continue;
            int s = r.tvertex;
            int id1 = t.v[(s + 1) % 3];
            int id2 = t.v[(s + 2) % 3];
            if (id1 == i1 || id2 == i1) {
                deleted[k] = 1;
                continue;
            }
            Vec3 d1 = normalize(vertices[id1].p - p);
            Vec3 d2 = normalize(vertices[id2].p - p);
            if (std::fabs(dot(d1, d2)) > 0.999) return true;
            Vec3 n = normalize(cross(d1, d2));
            deleted[k] = 0;
            if (dot(n, t.n) < 0.2) return true;
        }
        return false;
    }

    void update_triangles(int i0, const QVertex& v, const std::vector<int>& deleted, int& deleted_triangles) {
        Vec3 p;
        for (int k = 0; k < v.tcount; ++k) {
            const auto& r = refs[v.tstart + k];
            auto& t = triangles[r.tid];
            if (t.deleted) continue;
            if (deleted[k]) {
                t.deleted = 1;
                deleted_triangles++;
                continue;
            }
            t.v[r.tvertex] = i0;
            t.dirty = 1;
            t.err[0] = calculate_error(t.v[0], t.v[1], p);
            t.err[1] = calculate_error(t.v[1], t.v[2], p);
            t.err[2] = calculate_error(t.v[2], t.v[0], p);
            t.err[3] = std::min({t.err[0], t.err[1], t.err[2]});
            refs.push_back(r);
        }
    }

    void compact_mesh() {
        for (auto& v : vertices) v.tcount = 0;
        int dst = 0;
        for (size_t i = 0; i < triangles.size(); ++i) {
            if (!triangles[i].deleted) {
                triangles[dst] = triangles[i];
                for (int j = 0; j < 3; ++j) vertices[triangles[dst].v[j]].tcount = 1;
                dst++;
            }
        }
        triangles.resize(dst);
        int vdst = 0;
        for (size_t i = 0; i < vertices.size(); ++i) {
            if (vertices[i].tcount) {
                vertices[i].tstart = vdst;
                vertices[vdst].p = vertices[i].p;
                vdst++;
            }
        }
        for (auto& t : triangles) {
            for (int j = 0; j < 3; ++j) t.v[j] = vertices[t.v[j]].tstart;
        }
        vertices.resize(vdst);
    }

    void simplify(int target_count, double aggressiveness = 7.0) {
        if ((int)triangles.size() <= target_count) return;
        for (auto& t : triangles) t.deleted = 0;
        int deleted_triangles = 0;
        int triangle_count = (int)triangles.size();
        std::vector<int> deleted0, deleted1;

        for (int iteration = 0; iteration < 120; ++iteration) {
            if (triangle_count - deleted_triangles <= target_count) break;
            if (iteration % 5 == 0) update_mesh(iteration);
            for (auto& t : triangles) t.dirty = 0;

            double threshold = 1e-9 * std::pow((double)(iteration + 3), aggressiveness);
            for (size_t i = 0; i < triangles.size(); ++i) {
                auto& t = triangles[i];
                if (t.err[3] > threshold || t.deleted || t.dirty) continue;
                for (int j = 0; j < 3; ++j) {
                    if (t.err[j] > threshold) continue;
                    int i0 = t.v[j];
                    int i1 = t.v[(j + 1) % 3];
                    if (vertices[i0].border != vertices[i1].border) continue;
                    Vec3 p;
                    calculate_error(i0, i1, p);
                    deleted0.assign(vertices[i0].tcount, 0);
                    deleted1.assign(vertices[i1].tcount, 0);
                    if (flipped(p, i1, vertices[i0], deleted0)) continue;
                    if (flipped(p, i0, vertices[i1], deleted1)) continue;

                    vertices[i0].p = p;
                    vertices[i0].q += vertices[i1].q;
                    int tstart = (int)refs.size();
                    update_triangles(i0, vertices[i0], deleted0, deleted_triangles);
                    update_triangles(i0, vertices[i1], deleted1, deleted_triangles);
                    int tcount = (int)refs.size() - tstart;
                    if (tcount <= vertices[i0].tcount) {
                        if (tcount) std::memcpy(&refs[vertices[i0].tstart], &refs[tstart], tcount * sizeof(Ref));
                    } else {
                        vertices[i0].tstart = tstart;
                    }
                    vertices[i0].tcount = tcount;
                    break;
                }
                if (triangle_count - deleted_triangles <= target_count) break;
            }
        }
        compact_mesh();
    }
};

struct DSU {
    std::vector<int> p;
    DSU(int n) : p(n) { std::iota(p.begin(), p.end(), 0); }
    int find(int x) { while (p[x] != x) x = p[x] = p[p[x]]; return x; }
    void unite(int a, int b) { a = find(a); b = find(b); if (a != b) p[a] = b; }
};

void write_group_bin(const char* path, const Simplifier& s) {
    FILE* f = fopen(path, "wb");
    uint32_t nv = (uint32_t)s.vertices.size();
    uint32_t nt = (uint32_t)s.triangles.size();
    fwrite(&nv, 4, 1, f);
    fwrite(&nt, 4, 1, f);
    std::vector<float> vf(nv * 3);
    for (uint32_t i = 0; i < nv; ++i) {
        vf[i*3 + 0] = (float)s.vertices[i].p.x;
        vf[i*3 + 1] = (float)s.vertices[i].p.y;
        vf[i*3 + 2] = (float)s.vertices[i].p.z;
    }
    fwrite(vf.data(), sizeof(float), vf.size(), f);
    std::vector<uint32_t> tf(nt * 3);
    for (uint32_t i = 0; i < nt; ++i) {
        tf[i*3 + 0] = (uint32_t)s.triangles[i].v[0];
        tf[i*3 + 1] = (uint32_t)s.triangles[i].v[1];
        tf[i*3 + 2] = (uint32_t)s.triangles[i].v[2];
    }
    fwrite(tf.data(), sizeof(uint32_t), tf.size(), f);
    fclose(f);
}

int main(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr, "Usage: %s <3dmodel.model> <out_dir> <body_tris> <qmarks_tris> <sweat_tris>\n", argv[0]);
        return 1;
    }
    const char* xml_path = argv[1];
    const char* out_dir = argv[2];
    int target_body = atoi(argv[3]);
    int target_qmarks = atoi(argv[4]);
    int target_sweat = atoi(argv[5]);

    FILE* f = fopen(xml_path, "rb");
    if (!f) { perror("open xml"); return 1; }

    std::vector<Vec3> raw_v; raw_v.reserve(2600000);
    std::vector<int> t1, t2, t3;
    t1.reserve(5100000); t2.reserve(5100000); t3.reserve(5100000);

    char buf[512];
    double minx = 1e30, maxx = -1e30, miny = 1e30, maxy = -1e30;
    while (fgets(buf, sizeof(buf), f)) {
        char* p;
        if ((p = strstr(buf, "<vertex "))) {
            double x, y, z;
            if (sscanf(p, "<vertex x=\"%lf\" y=\"%lf\" z=\"%lf\"", &x, &y, &z) == 3) {
                raw_v.push_back({x, y, z});
                minx = std::min(minx, x); maxx = std::max(maxx, x);
                miny = std::min(miny, y); maxy = std::max(maxy, y);
            }
        } else if ((p = strstr(buf, "<triangle "))) {
            int a, b, c;
            if (sscanf(p, "<triangle v1=\"%d\" v2=\"%d\" v3=\"%d\"", &a, &b, &c) == 3) {
                t1.push_back(a); t2.push_back(b); t3.push_back(c);
            }
        }
    }
    fclose(f);
    int nv = (int)raw_v.size(), nt = (int)t1.size();
    printf("Parsed %d verts, %d tris\n", nv, nt);

    // Transform into Three.js Y-up, +Z-front coords:
    //   x_new = x - centerX
    //   y_new = z - 6.5 (aligns Y=0 precisely to bottom of fingers gripping screen edge!)
    //   z_new = -(y - centerY)
    double cx = (minx + maxx) * 0.5;
    double cy = (miny + maxy) * 0.5;
    for (auto& v : raw_v) {
        double nx = v.x - cx;
        double ny = v.z - 6.5;
        double nz = -(v.y - cy);
        v = {nx, ny, nz};
    }

    // Separate connected components via DSU
    DSU dsu(nv);
    for (int i = 0; i < nt; ++i) {
        dsu.unite(t1[i], t2[i]);
        dsu.unite(t2[i], t3[i]);
    }

    struct CInfo { int root; int tris = 0; double minx=1e30, maxx=-1e30, miny=1e30, maxy=-1e30; };
    std::vector<int> root_to_idx(nv, -1);
    std::vector<CInfo> comps;
    for (int i = 0; i < nt; ++i) {
        int r = dsu.find(t1[i]);
        if (root_to_idx[r] == -1) {
            root_to_idx[r] = (int)comps.size();
            comps.push_back({r, 0, 1e30, -1e30, 1e30, -1e30});
        }
        auto& ci = comps[root_to_idx[r]];
        ci.tris++;
        for (int vi : {t1[i], t2[i], t3[i]}) {
            ci.minx = std::min(ci.minx, raw_v[vi].x); ci.maxx = std::max(ci.maxx, raw_v[vi].x);
            ci.miny = std::min(ci.miny, raw_v[vi].y); ci.maxy = std::max(ci.maxy, raw_v[vi].y);
        }
    }

    // Classify each component into: 0=body (largest), 2=sweat (left side Y in [80..103], compact teardrop), 1=qmarks (all other ?)
    int body_idx = 0;
    for (int i = 1; i < (int)comps.size(); ++i) {
        if (comps[i].tris > comps[body_idx].tris) body_idx = i;
    }
    std::vector<int> comp_group(comps.size(), 1);
    for (int i = 0; i < (int)comps.size(); ++i) {
        if (i == body_idx) {
            comp_group[i] = 0;
        } else {
            double mx = 0.5 * (comps[i].minx + comps[i].maxx);
            double my = 0.5 * (comps[i].miny + comps[i].maxy);
            double span_y = comps[i].maxy - comps[i].miny;
            // The 2 left sweat drops sit at X ~ [-54..-42], Y_new = Z_orig - 6.5 in [82..100], span < 12mm
            if (mx < -35.0 && my > 80.0 && my < 104.0 && span_y < 12.0) {
                comp_group[i] = 2; // sweat
            } else {
                comp_group[i] = 1; // qmarks
            }
        }
    }

    const char* gnames[3] = {"body", "qmarks", "sweat"};
    int targets[3] = {target_body, target_qmarks, target_sweat};

    for (int g = 0; g < 3; ++g) {
        Simplifier simp;
        std::vector<int> vmap(nv, -1);
        for (int i = 0; i < nt; ++i) {
            int ci = root_to_idx[dsu.find(t1[i])];
            if (comp_group[ci] != g) continue;
            int idx[3] = {t1[i], t2[i], t3[i]};
            QTri qt;
            for (int k = 0; k < 3; ++k) {
                if (vmap[idx[k]] == -1) {
                    vmap[idx[k]] = (int)simp.vertices.size();
                    QVertex qv; qv.p = raw_v[idx[k]];
                    simp.vertices.push_back(qv);
                }
                qt.v[k] = vmap[idx[k]];
            }
            simp.triangles.push_back(qt);
        }
        printf("Group %-7s: %7zu verts, %7zu tris -> simplifying to %d...\n",
               gnames[g], simp.vertices.size(), simp.triangles.size(), targets[g]);
        simp.simplify(targets[g], 7.0);
        printf("  -> Result  : %7zu verts, %7zu tris\n", simp.vertices.size(), simp.triangles.size());
        char out_path[512];
        snprintf(out_path, sizeof(out_path), "%s/peeker_%s.bin", out_dir, gnames[g]);
        write_group_bin(out_path, simp);
    }
    return 0;
}
