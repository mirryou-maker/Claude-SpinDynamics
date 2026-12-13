// test_graph_staleness_gpu.cpp -- a captured CUDA graph must never replay an
// old parameter value. For every mutable input of the T=0 RK4 and Heun graph
// paths: run some steps (graph captured), change the parameter on the live
// object, run on, and require the same trajectory as an integrator created
// after the change. Each case also requires that the change matters, so that a
// setter without effect cannot pass.
// The adaptive RK45 has no graph but reuses its last slope (FSAL); the same
// changes must invalidate that slope.
// Tag: [graph_stale][gpu][regression]

#ifdef MICROMAG_CUDA

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <functional>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "micromag/demag_gpu.hpp"
#include "micromag/dmi_gpu.hpp"
#include "micromag/effective_field_gpu_iface.hpp"
#include "micromag/exchange_gpu.hpp"
#include "micromag/field.hpp"
#include "micromag/field_kernels_gpu.hpp"
#include "micromag/geom_mask.hpp"
#include "micromag/heun_integrator_gpu.hpp"
#include "micromag/magnetoelastic_gpu.hpp"
#include "micromag/material_field.hpp"
#include "micromag/region_map.hpp"
#include "micromag/rk45_integrator_gpu.hpp"
#include "micromag/rk4_integrator_gpu.hpp"
#include "micromag/rkky_gpu.hpp"
#include "micromag/spin_torque_gpu.hpp"
#include "micromag/surface_anisotropy_gpu.hpp"
#include "micromag/zeeman_spatial_gpu.hpp"
#include "gpu_test_tol.hpp"

using namespace micromag;

namespace {

constexpr Real kDt = 1e-14;

double max_diff(const VectorField3D& a, const VectorField3D& b) {
    double d = 0;
    for (Index i = 0; i < a.size(); ++i)
        d = std::max({d, std::abs(a[i].x - b[i].x), std::abs(a[i].y - b[i].y),
                      std::abs(a[i].z - b[i].z)});
    return d;
}

StructuredGrid test_grid() { return StructuredGrid(12, 12, 2, 4e-9, 4e-9, 2e-9); }

VectorField3D textured(const StructuredGrid& g) {
    VectorField3D m(g);
    for (Index k = 0; k < g.nz(); ++k)
        for (Index j = 0; j < g.ny(); ++j)
            for (Index i = 0; i < g.nx(); ++i)
                m.at(i, j, k) = Vec3{std::cos(0.3 * i), 0.4 + std::sin(0.2 * j), 0.9 - 0.3 * k};
    m.normalize();
    return m;
}

// Advance `n` steps with integrator `I` (RK4 or Heun) through the FieldSum path.
void advance(RK4IntegratorGPU& I, const Material& mat, IDemagGPU& d, FieldSumGPU& f,
             SpinTorqueSumGPU* tq, int n) {
    for (int k = 0; k < n; ++k) { if (tq) I.step(mat, d, f, *tq); else I.step(mat, d, f); }
}
void advance(HeunIntegratorGPU& I, const Material& mat, IDemagGPU& d, FieldSumGPU& f,
             SpinTorqueSumGPU* tq, int n) {
    for (int k = 0; k < n; ++k) I.step(mat, d, f, 0.0, tq);
}

template <class Integ>
void check_one(const std::string& what, const Material& mat, IDemagGPU& demag,
               FieldSumGPU& fields, SpinTorqueSumGPU* tq,
               const std::function<void()>& reset, const std::function<void()>& change) {
    INFO(what);
    const StructuredGrid g = test_grid();
    const VectorField3D m0 = textured(g);
    VectorField3D mid(g), live(g), fresh(g), unchanged(g);

    reset();
    Integ a(g, kDt);
    a.upload(m0);
    advance(a, mat, demag, fields, tq, 4);       // graph captured with the old value
    a.download(mid);
    advance(a, mat, demag, fields, tq, 60);
    a.download(unchanged);                       // control: no change

    a.upload(mid);
    change();                                    // live object, same integrator
    advance(a, mat, demag, fields, tq, 60);
    a.download(live);

    Integ b(g, kDt);                             // reference: created after the change
    b.upload(mid);
    advance(b, mat, demag, fields, tq, 60);
    b.download(fresh);

    CHECK(max_diff(live, fresh) < gtol(1e-12, 1e-5));
    CHECK(max_diff(unchanged, fresh) > 1e-4);
}

// RK45 with a fixed step: change an input between two steps; the next step must
// equal the first step of an integrator created after the change.
void check_rk45(const std::string& what, const Material& mat, IDemagGPU& demag,
                FieldSumGPU& fields, SpinTorqueSumGPU* tq,
                const std::function<void()>& reset, const std::function<void()>& change) {
    INFO(what);
    const StructuredGrid g = test_grid();
    RK45IntegratorGPU::Options o;
    o.dt_init = o.dt_min = o.dt_max = 1e-13;
    o.rtol = o.atol = 1.0;
    auto step = [&](RK45IntegratorGPU& I) {
        if (tq) I.step(mat, demag, fields, *tq); else I.step(mat, demag, fields);
    };
    VectorField3D mid(g), live(g), fresh(g);
    reset();
    RK45IntegratorGPU a(g, o), b(g, o);
    a.upload(textured(g));
    step(a);
    a.download(mid);
    change();
    step(a);
    a.download(live);
    b.upload(mid);
    step(b);
    b.download(fresh);
    CHECK(max_diff(live, fresh) < gtol(1e-12, 3e-6));
}

void check_both(const std::string& what, const Material& mat, IDemagGPU& demag,
                FieldSumGPU& fields, SpinTorqueSumGPU* tq,
                const std::function<void()>& reset, const std::function<void()>& change) {
    check_one<RK4IntegratorGPU>(what + " / RK4", mat, demag, fields, tq, reset, change);
    check_one<HeunIntegratorGPU>(what + " / Heun", mat, demag, fields, tq, reset, change);
    check_rk45(what + " / RK45", mat, demag, fields, tq, reset, change);
}

Material base_material() {
    Material mat = Material::permalloy();
    mat.alpha = 0.1;
    mat.K_uniaxial = 0;
    return mat;
}

}  // namespace

TEST_CASE("Graph replay: spin-torque parameter changes take effect",
          "[graph_stale][spin_torque][gpu][regression]") {
    const StructuredGrid g = test_grid();
    const Material mat = base_material();
    DemagFieldGPU demag(g);
    ExchangeFieldGPU exch(g);
    FieldSumGPU f; f.add(exch);

    SlonczewskiSTTGPU stt(g, 0.0, 0.5, 2e-9, Vec3{0, 0, 1});
    SpinTorqueSumGPU t1; t1.add(stt);
    check_both("STT J", mat, demag, f, &t1, [&] { stt.set_J(0); }, [&] { stt.set_J(2e13); });

    SpinOrbitTorqueGPU sot(g, 0.0, 0.2, 2e-9, Vec3{0, 1, 0});
    SpinTorqueSumGPU t2; t2.add(sot);
    check_both("SOT J_c", mat, demag, f, &t2, [&] { sot.set_J_c(0); }, [&] { sot.set_J_c(2e13); });

    ZhangLiSTTGPU zl(g, Vec3{0, 0, 0}, 0.5, 0.1);
    SpinTorqueSumGPU t3; t3.add(zl);
    check_both("Zhang-Li J", mat, demag, f, &t3, [&] { zl.set_J(Vec3{0, 0, 0}); },
               [&] { zl.set_J(Vec3{5e13, 0, 0}); });
}

TEST_CASE("Graph replay: scalar field parameter changes take effect",
          "[graph_stale][gpu][regression]") {
    const StructuredGrid g = test_grid();
    const Material mat = base_material();
    DemagFieldGPU demag(g);
    ExchangeFieldGPU exch(g);
    auto run = [&](const char* what, IEffectiveFieldGPU& fld,
                   const std::function<void()>& reset, const std::function<void()>& change) {
        FieldSumGPU f; f.add(exch); f.add(fld);
        check_both(what, mat, demag, f, nullptr, reset, change);
    };

    ZeemanFieldGPU zee(g, Vec3{0, 0, 0});
    run("Zeeman H_ext", zee, [&] { zee.set_H_ext(Vec3{0, 0, 0}); },
        [&] { zee.set_H_ext(Vec3{0, 0, 1e6}); });

    InterfacialDMIFieldGPU idmi(g);
    run("interfacial D", idmi, [&] { idmi.set_D(0); }, [&] { idmi.set_D(3e-3); });
    run("interfacial open_bc", idmi, [&] { idmi.set_D(3e-3); idmi.set_open_bc(false); },
        [&] { idmi.set_open_bc(true); });
    BulkDMIFieldGPU bdmi(g);
    run("bulk D", bdmi, [&] { bdmi.set_D(0); }, [&] { bdmi.set_D(3e-3); });

    CubicAnisotropyFieldGPU cub(g, 0, 0);
    run("cubic Kc1", cub, [&] { cub.set_Kc1(0); }, [&] { cub.set_Kc1(5e5); });
    run("cubic Kc2", cub, [&] { cub.set_Kc1(0); cub.set_Kc2(0); }, [&] { cub.set_Kc2(5e6); });
    run("cubic axes", cub,
        [&] { cub.set_Kc2(0); cub.set_Kc1(5e5); cub.set_axes(Vec3{1, 0, 0}, Vec3{0, 1, 0}); },
        [&] { const double s = std::sqrt(0.5); cub.set_axes(Vec3{s, s, 0}, Vec3{-s, s, 0}); });

    MagnetoelasticFieldGPU me(-2e7, -2e7, g);
    run("strain exx", me, [&] { me.set_strain(0); }, [&] { me.set_exx(1e-2); });
    run("strain tensor", me, [&] { me.set_strain(0); }, [&] { me.set_strain(0, 1e-2, 0, 5e-3); });
    run("B1", me, [&] { me.set_strain(1e-2); me.set_B1(0); }, [&] { me.set_B1(-2e7); });

    SurfaceAnisotropyFieldGPU surf(0, g);
    run("surface Ks", surf, [&] { surf.set_Ks(0); }, [&] { surf.set_Ks(2e-3); });

    RKKYFieldGPU rkky(g, 0, 1e-9);
    VectorField3D ref(g); ref.set_uniform(Vec3{0, 0, 1});
    VectorField3D ref2(g); ref2.set_uniform(Vec3{0, 1, 0});
    run("RKKY J", rkky, [&] { rkky.set_ref(ref); rkky.set_J(0); }, [&] { rkky.set_J(-2e-3); });
    run("RKKY reference", rkky, [&] { rkky.set_J(-2e-3); rkky.set_ref(ref); },
        [&] { rkky.set_ref(ref2); });

    ZeemanFieldSpatialGPU zs(g);
    VectorField3D h0(g); h0.set_uniform(Vec3{0, 0, 0});
    VectorField3D h1(g); h1.set_uniform(Vec3{0, 0, 1e6});
    run("spatial Zeeman", zs, [&] { zs.set_field(h0); }, [&] { zs.set_field(h1); });
}

TEST_CASE("Graph replay: per-cell material, exchange geometry and demag Ms changes take effect",
          "[graph_stale][gpu][regression]") {
    const StructuredGrid g = test_grid();
    const Material mat = base_material();
    MaterialField3D half(g, mat);
    for (Index i = 0; i < g.size(); ++i)
        if (i % g.nx() < g.nx() / 2) {
            half.Ms_field()[i] = 0.4 * mat.Ms;
            half.A_field()[i] = 0.3 * mat.A_exchange;
            half.K_field()[i] = 5e5;
        }
    DemagFieldGPU demag(g);
    ExchangeFieldGPU exch(g);
    {
        FieldSumGPU f; f.add(exch);
        check_both("exchange material field", mat, demag, f, nullptr,
                   [&] { exch.clear_material_field(); }, [&] { exch.set_material_field(half); });
        exch.clear_material_field();
        check_both("demag Ms field", mat, demag, f, nullptr,
                   [&] { demag.clear_Ms_field(); }, [&] { demag.set_material_field(half); });
        demag.clear_Ms_field();
        RegionMap rm(g);
        rm.def_region(1, rect(g, 24e-9, 24e-9));
        exch.set_region_map(rm);
        check_both("inter-region exchange", mat, demag, f, nullptr,
                   [&] { exch.clear_inter_exchange(); },
                   [&] { exch.set_inter_exchange(0, 1, 0.0); });
        exch.clear_region_map();
    }
    {
        UniaxialAnisotropyFieldGPU ani(g);
        FieldSumGPU f; f.add(exch); f.add(ani);
        check_both("anisotropy material field", mat, demag, f, nullptr,
                   [&] { ani.clear_material_field(); }, [&] { ani.set_material_field(half); });
    }
    {
        InterfacialDMIFieldGPU dmi(g, 3e-3);
        FieldSumGPU f; f.add(exch); f.add(dmi);
        check_both("DMI material field", mat, demag, f, nullptr,
                   [&] { dmi.clear_D_field(); }, [&] { dmi.set_material_field(half); });
    }
}

TEST_CASE("Revision numbers combine without collisions",
          "[graph_stale][gpu][regression]") {
    // Revisions are small consecutive integers; every ordered pair and every
    // (a, b, c) with small entries must give its own number.
    std::set<unsigned long long> seen;
    size_t n = 0;
    for (unsigned long long a = 0; a < 300; ++a)
        for (unsigned long long b = 0; b < 300; ++b, ++n) seen.insert(mix_graph_revision(a, b));
    CHECK(seen.size() == n);
    seen.clear(); n = 0;
    for (unsigned long long a = 0; a < 50; ++a)
        for (unsigned long long b = 0; b < 50; ++b)
            for (unsigned long long c = 0; c < 50; ++c, ++n)
                seen.insert(mix_graph_revision(mix_graph_revision(a, b), c));
    CHECK(seen.size() == n);
}

TEST_CASE("Graph replay: several inputs changed together (fixed-field overloads)",
          "[graph_stale][gpu][regression]") {
    const StructuredGrid g = test_grid();
    const Material mat = base_material();
    MaterialField3D half(g, mat);
    for (Index i = 0; i < g.size(); ++i)
        if (i % g.nx() < g.nx() / 2) {
            half.Ms_field()[i] = 0.4 * mat.Ms;
            half.A_field()[i] = 0.3 * mat.A_exchange;
        }
    const VectorField3D m0 = textured(g);
    auto check = [&](auto make) {
        for (int offset = 0; offset < 3; ++offset) {     // other revision parities
            DemagFieldGPU demag(g);
            std::vector<std::unique_ptr<ZeemanFieldGPU>> other;
            for (int k = 0; k < offset; ++k)
                other.push_back(std::make_unique<ZeemanFieldGPU>(g, Vec3{0, 0, 0}));
            ExchangeFieldGPU exch(g);
            ZeemanFieldGPU zee(g, Vec3{0, 0, 1e5});
            VectorField3D mid(g), live(g), fresh(g);
            auto a = make(), b = make();
            a->upload(m0);
            for (int k = 0; k < 4; ++k) a->step(mat, demag, exch, zee);
            a->download(mid);
            demag.set_material_field(half);
            exch.set_material_field(half);
            for (int k = 0; k < 20; ++k) a->step(mat, demag, exch, zee);
            a->download(live);
            b->upload(mid);
            for (int k = 0; k < 20; ++k) b->step(mat, demag, exch, zee);
            b->download(fresh);
            CHECK(max_diff(live, fresh) < gtol(1e-12, 1e-5));
        }
    };
    check([&] { return std::make_unique<RK4IntegratorGPU>(g, kDt); });
    check([&] { return std::make_unique<HeunIntegratorGPU>(g, kDt); });
    RK45IntegratorGPU::Options o;
    o.dt_init = o.dt_min = o.dt_max = 1e-13;
    o.rtol = o.atol = 1.0;
    check([&] { return std::make_unique<RK45IntegratorGPU>(g, o); });

    RK4IntegratorGPU r(g, kDt);
    HeunIntegratorGPU h(g, kDt);
    CHECK_THROWS_AS(r.set_dt(0), std::invalid_argument);
    CHECK_THROWS_AS(h.set_dt(-1e-15), std::invalid_argument);
}

TEST_CASE("Graph replay: passing a different object re-captures",
          "[graph_stale][gpu][regression]") {
    const StructuredGrid g = test_grid();
    const Material mat = base_material();
    const VectorField3D m0 = textured(g);
    DemagFieldGPU demag(g);
    ZeroDemagGPU  no_demag;
    ExchangeFieldGPU exch(g);
    ZeemanFieldGPU z1(g, Vec3{0, 0, 0}), z2(g, Vec3{0, 0, 1e6});
    FieldSumGPU f1; f1.add(exch); f1.add(z1);
    FieldSumGPU f2; f2.add(exch); f2.add(z2);
    VectorField3D live(g), fresh(g);

    RK4IntegratorGPU a(g, kDt); a.upload(m0);
    for (int k = 0; k < 4; ++k) a.step(mat, demag, f1);
    a.upload(m0);
    for (int k = 0; k < 60; ++k) a.step(mat, demag, f2);
    a.download(live);
    RK4IntegratorGPU b(g, kDt); b.upload(m0);
    for (int k = 0; k < 60; ++k) b.step(mat, demag, f2);
    b.download(fresh);
    CHECK(max_diff(live, fresh) < gtol(1e-12, 1e-5));

    // Fixed-field overloads: other Zeeman object, then other demag.
    auto fixed = [&](auto& I, IDemagGPU& d, ZeemanFieldGPU& z, int n) {
        for (int k = 0; k < n; ++k) I.step(mat, d, exch, z);
    };
    a.upload(m0); fixed(a, demag, z1, 4);
    a.upload(m0); fixed(a, no_demag, z2, 60); a.download(live);
    b.upload(m0); RK4IntegratorGPU c(g, kDt); c.upload(m0); fixed(c, no_demag, z2, 60); c.download(fresh);
    CHECK(max_diff(live, fresh) < gtol(1e-12, 1e-5));

    HeunIntegratorGPU h(g, kDt), h2(g, kDt);
    h.upload(m0); fixed(h, demag, z1, 4);
    h.upload(m0); fixed(h, no_demag, z2, 60); h.download(live);
    h2.upload(m0); fixed(h2, no_demag, z2, 60); h2.download(fresh);
    CHECK(max_diff(live, fresh) < gtol(1e-12, 1e-5));
}

TEST_CASE("RK45 GPU: upload and material change invalidate the stored slope",
          "[graph_stale][gpu][regression]") {
    const StructuredGrid g = test_grid();
    Material mat = base_material();
    DemagFieldGPU demag(g);
    ExchangeFieldGPU exch(g);
    ZeemanFieldGPU zee(g, Vec3{0, 0, 5e5});
    RK45IntegratorGPU::Options o;
    o.dt_init = o.dt_min = o.dt_max = 1e-13;
    o.rtol = o.atol = 1.0;
    VectorField3D uni(g), live(g), fresh(g);
    uni.set_uniform(Vec3{0.6, 0, 0.8});

    RK45IntegratorGPU a(g, o), b(g, o);
    a.upload(textured(g));
    a.step(mat, demag, exch, zee);
    a.upload(uni);                               // new state, same object
    a.step(mat, demag, exch, zee);
    a.download(live);
    b.upload(uni);
    b.step(mat, demag, exch, zee);
    b.download(fresh);
    CHECK(max_diff(live, fresh) < gtol(1e-12, 1e-6));

    mat.alpha = 0.7;                             // new material, then a new field
    for (int what = 0; what < 2; ++what) {
        if (what == 1) zee.set_H_ext(Vec3{9e5, 0, 0});
        VectorField3D mid(g);
        a.download(mid);
        a.step(mat, demag, exch, zee);
        a.download(live);
        RK45IntegratorGPU c(g, o);
        c.upload(mid);
        c.step(mat, demag, exch, zee);
        c.download(fresh);
        CHECK(max_diff(live, fresh) < gtol(1e-12, 1e-6));
    }

    a.set_dt(2e-14);
    CHECK(std::abs(a.step(mat, demag, exch, zee) - 2e-14) < 1e-20);
}

#endif  // MICROMAG_CUDA
