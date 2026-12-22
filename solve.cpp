// PC-3146: Local + radially-global kinetic toroidal ITG eigenvalue scan with
// kinetic energetic ions (fusion alphas / NBI ions: slowing-down; ICRH minority: hot Maxwellian),
// compared against matched-profile controls that omit the energetic-ion kinetic response.
// See README.md for equations and normalisation.
#include <bits/stdc++.h>
#include <omp.h>
using namespace std;
using cd = complex<double>;

static void gauleg(int n, double a, double b, vector<double>& x, vector<double>& w) {
  x.resize(n); w.resize(n);
  for (int i = 0; i < (n + 1) / 2; i++) {
    double z = cos(M_PI * (i + 0.75) / (n + 0.5)), pp = 0, z1;
    do {
      double p1 = 1, p2 = 0;
      for (int j = 0; j < n; j++) { double p3 = p2; p2 = p1; p1 = ((2 * j + 1) * z * p2 - j * p3) / (j + 1); }
      pp = n * (z * p1 - p2) / (z * z - 1); z1 = z; z = z1 - p1 / pp;
    } while (fabs(z - z1) > 1e-15);
    x[i] = 0.5 * (a + b) - 0.5 * (b - a) * z; x[n - 1 - i] = 0.5 * (a + b) + 0.5 * (b - a) * z;
    w[i] = w[n - 1 - i] = (b - a) / ((1 - z * z) * pp * pp);
  }
}

// ---------------- species & velocity grid ----------------
struct Species {
  double Z = 1, m = 1, tau = 1;   // charge, mass/m_i, T/T_i (Maxwellian only)
  int kind = 0;                   // 0 Maxwellian, 1 isotropic slowing-down
  double va = 0, vc = 0, dl = 0.05; // SD: birth speed, critical speed (units v_ti), cutoff width (fraction of va)
  vector<double> w, F, G, E, vpar, vperp;  // node data; F normalised to unit density; G=-dF/dE
  double sumG = 0;
  void build(int Nv, int Nx) {
    vector<double> xv, wv, xx, wx;
    double vmax = kind == 0 ? 5.5 * sqrt(tau / m) : va * (1 + 6 * dl);
    gauleg(Nv, 0, vmax, xv, wv); gauleg(Nx, -1, 1, xx, wx);
    w.clear(); F.clear(); G.clear(); E.clear(); vpar.clear(); vperp.clear();
    for (int i = 0; i < Nv; i++) {
      double v = xv[i], f, g;
      if (kind == 0) { f = exp(-m * v * v / (2 * tau)); g = f / tau; }
      else {
        double s = (v - va) / (dl * va), d3 = v * v * v + vc * vc * vc;
        f = 0.5 * erfc(s) / d3;
        double fp = -exp(-s * s) / (sqrt(M_PI) * dl * va) / d3 - 0.5 * erfc(s) * 3 * v * v / (d3 * d3);
        g = -fp / (m * v);
      }
      for (int j = 0; j < Nx; j++) {
        w.push_back(2 * M_PI * v * v * wv[i] * wx[j]); F.push_back(f); G.push_back(g);
        E.push_back(0.5 * m * v * v); vpar.push_back(v * xx[j]); vperp.push_back(v * sqrt(1 - xx[j] * xx[j]));
      }
    }
    double S = 0; for (size_t k = 0; k < w.size(); k++) S += w[k] * F[k];
    sumG = 0; for (size_t k = 0; k < w.size(); k++) { F[k] /= S; G[k] /= S; sumG += w[k] * G[k]; }
  }
};

// per-(species, ky, kpar) tables
struct Tab {
  double ky, Z;
  vector<double> a, b, wd, kv, Gk, Fk, FkE, aE;
  void build(const Species& s, double ky_, double kpar) {
    ky = ky_; Z = s.Z; size_t n = s.w.size();
    a.resize(n); b.resize(n); wd.resize(n); kv.resize(n); Gk.resize(n); Fk.resize(n); FkE.resize(n); aE.resize(n);
    for (size_t k = 0; k < n; k++) {
      double arg = ky * s.m * s.vperp[k] / s.Z;
      double j0 = cyl_bessel_j(0.0, arg), j1 = cyl_bessel_j(1.0, arg);
      a[k] = s.w[k] * j0 * j0;
      b[k] = s.w[k] * (-j0 * j1 * (s.m * s.vperp[k] / s.Z) / ky);   // w * dJ0^2/d(k_perp^2) at kx=0
      wd[k] = (ky / s.Z) * s.m * (s.vpar[k] * s.vpar[k] + 0.5 * s.vperp[k] * s.vperp[k]);
      kv[k] = kpar * s.vpar[k];
      Gk[k] = s.G[k]; Fk[k] = (ky / s.Z) * s.F[k];
      FkE[k] = s.kind == 0 ? Fk[k] * (s.E[k] / s.tau - 1.5) : 0.0;
      aE[k] = a[k] * s.E[k];
    }
  }
};
// Moments at given omega: S0 = sum a N/den = om*A0 - RLn*B0 - RLT*C0 ; same for D2 (b) and heat flux (aE)
struct Mom { cd A0, B0, C0, A2, B2, C2, AQ, BQ, CQ; };
static Mom moments(const Tab& t, cd om) {
  Mom M{}; size_t n = t.a.size();
  double ar = 0, ai = 0, br = 0, bi = 0, cr = 0, ci = 0, a2r = 0, a2i = 0, b2r = 0, b2i = 0, c2r = 0, c2i = 0,
         aqr = 0, aqi = 0, bqr = 0, bqi = 0, cqr = 0, cqi = 0;
  double orr = om.real(), oi = om.imag();
#pragma omp simd reduction(+:ar,ai,br,bi,cr,ci,a2r,a2i,b2r,b2i,c2r,c2i,aqr,aqi,bqr,bqi,cqr,cqi)
  for (size_t k = 0; k < n; k++) {
    double dr = orr - t.wd[k] - t.kv[k], inv = 1.0 / (dr * dr + oi * oi);
    double rr = dr * inv, ri = -oi * inv;  // 1/den
    double g = t.Gk[k], f = t.Fk[k], fe = t.FkE[k];
    ar += t.a[k] * g * rr; ai += t.a[k] * g * ri; br += t.a[k] * f * rr; bi += t.a[k] * f * ri; cr += t.a[k] * fe * rr; ci += t.a[k] * fe * ri;
    a2r += t.b[k] * g * rr; a2i += t.b[k] * g * ri; b2r += t.b[k] * f * rr; b2i += t.b[k] * f * ri; c2r += t.b[k] * fe * rr; c2i += t.b[k] * fe * ri;
    aqr += t.aE[k] * g * rr; aqi += t.aE[k] * g * ri; bqr += t.aE[k] * f * rr; bqi += t.aE[k] * f * ri; cqr += t.aE[k] * fe * rr; cqi += t.aE[k] * fe * ri;
  }
  M.A0 = {ar, ai}; M.B0 = {br, bi}; M.C0 = {cr, ci}; M.A2 = {a2r, a2i}; M.B2 = {b2r, b2i}; M.C2 = {c2r, c2i};
  M.AQ = {aqr, aqi}; M.BQ = {bqr, bqi}; M.CQ = {cqr, cqi};
  return M;
}

// ---------------- local plasma state ----------------
// mode for fast ions: 0 kinetic, 1 dilution only (no fluctuation response), 2 adiabatic (Boltzmann) only
struct Local { double tau_e, ni, RLni, RLTi, nf, RLnf, RLTf; int fmode; };
struct Model {
  Species ion, fast; double kpar; bool has_fast = true;
};
// Quasineutral dispersion D(omega) and its k_perp^2 derivative D2; flux per |phi|^2
static inline cd Dval(const Model& Mo, const Local& L, const Mom& mi, const Mom* mf, cd om, cd* D2 = nullptr) {
  cd S0 = om * mi.A0 - L.RLni * mi.B0 - L.RLTi * mi.C0;
  cd D = 1.0 / L.tau_e + Mo.ion.Z * Mo.ion.Z * L.ni * (Mo.ion.sumG - S0);
  cd d2 = -Mo.ion.Z * Mo.ion.Z * L.ni * (om * mi.A2 - L.RLni * mi.B2 - L.RLTi * mi.C2);
  if (mf && L.nf > 0 && L.fmode != 1) {
    double z2n = Mo.fast.Z * Mo.fast.Z * L.nf;
    D += z2n * Mo.fast.sumG;
    if (L.fmode == 0) {
      D -= z2n * (om * mf->A0 - L.RLnf * mf->B0 - L.RLTf * mf->C0);
      d2 -= z2n * (om * mf->A2 - L.RLnf * mf->B2 - L.RLTf * mf->C2);
    }
  }
  if (D2) *D2 = d2;
  return D;
}
static double GMIN = 0.02;
static const double QSIGN = 1.0;  // Q = -ky Z n Im(phi* dp)/|phi|^2  (fixed by smoke test: ITG ion flux > 0)

struct Root { bool ok = false; cd om; double qi = 0, qf = 0; int iters = 0; };

struct KyTabs { Tab ti, tf; };
static Root newton_local(const Model& Mo, const Local& L, const KyTabs& T, cd om, double gmin) {
  Root R;
  auto f = [&](cd w) { Mom mi = moments(T.ti, w); Mom mf; const Mom* pf = nullptr;
    if (Mo.has_fast && L.nf > 0 && L.fmode == 0) { mf = moments(T.tf, w); pf = &mf; }
    return Dval(Mo, L, mi, pf, w); };
  for (int it = 0; it < 60; it++) {
    if (om.imag() < 0.3 * gmin) om = cd(om.real(), 0.3 * gmin);
    cd d = f(om); double h = 1e-7 * (1 + abs(om));
    cd dp = (f(om + cd(0, h)) - d) / cd(0, h);
    cd step = d / dp; double lim = 0.5 * (0.2 + abs(om));
    if (abs(step) > lim) step *= lim / abs(step);
    om -= step; R.iters = it + 1;
    if (!isfinite(om.real()) || !isfinite(om.imag())) return R;
    if (abs(step) < 1e-10 * (1 + abs(om))) {
      if (om.imag() < gmin) return R;
      if (abs(f(om)) > 1e-7 * (1.0 / L.tau_e + 1)) return R;
      R.ok = true; R.om = om;
      Mom mi = moments(T.ti, om);
      R.qi = QSIGN * T.ti.ky * Mo.ion.Z * L.ni * (Mo.ion.Z * (om * mi.AQ - L.RLni * mi.BQ - L.RLTi * mi.CQ)).imag();
      if (Mo.has_fast && L.nf > 0 && L.fmode == 0) {
        Mom mf = moments(T.tf, om);
        R.qf = QSIGN * T.tf.ky * Mo.fast.Z * L.nf * (Mo.fast.Z * (om * mf.AQ - L.RLnf * mf.BQ - L.RLTf * mf.CQ)).imag();
      }
      return R;
    }
  }
  return R;
}
static Root most_unstable(const Model& Mo, const Local& L, const KyTabs& T, const cd* prev, double gmin) {
  double ky = T.ti.ky; Root best;
  vector<cd> guesses;
  if (prev) guesses.push_back(*prev);
  for (double wr : {-1.0, -0.3, 0.2, 0.6, 1.2, 2.5}) for (double g : {0.1, 0.4, 1.0})
    guesses.push_back(cd(wr * max(ky, 0.15) * 3, g * max(ky, 0.15) * 2));
  for (auto& g : guesses) {
    Root r = newton_local(Mo, L, T, g, gmin);
    if (r.ok && (!best.ok || r.om.imag() > best.om.imag())) best = r;
  }
  return best;
}

// ---------------- radially global (radial-envelope) eigenproblem ----------------
struct Profile {
  int fam, eidx; double nf0, wf, g0, g1, wT, r0, RLne, tau_e, q;
};
static const double ASPECT = 3.0;
static Local local_at(const Profile& P, double r, int fmode) {
  Local L; L.tau_e = P.tau_e; L.fmode = fmode;
  L.RLTi = P.g0 + P.g1 * exp(-pow((r - P.r0) / P.wT, 2));
  double nf = P.nf0 * exp(-pow(r / P.wf, 2)); double RLnf = 2 * ASPECT * r / (P.wf * P.wf);
  L.nf = nf; L.RLnf = RLnf; L.RLTf = 0;
  return L;
}
// fill main-ion density/gradient from quasineutrality (ne=1, Zi=1)
static void qn_fill(Local& L, double Zf, double RLne) {
  L.ni = 1 - Zf * L.nf; L.RLni = (RLne - Zf * L.nf * L.RLnf) / L.ni;
}
struct GRes { bool ok = false; cd om; double edge = 0, width = 0; int N = 0; };
static GRes global_mode(const Model& Mo, const Profile& P, int fmode, const KyTabs& T, double rhos, cd om0, double hx) {
  GRes G;
  double half = min(0.35, P.r0 - 0.05);
  int N = (int)ceil(2 * half / rhos / hx); N = max(N, 200); double h = 2 * half / rhos / (N + 1);
  G.N = N;
  vector<Local> Ls(N);
  for (int j = 0; j < N; j++) {
    double r = P.r0 - half + (j + 1) * h * rhos;
    Ls[j] = local_at(P, r, fmode); qn_fill(Ls[j], Mo.fast.Z, P.RLne);
  }
  vector<cd> D0(N), D2(N), dg(N), u(N);
  auto assemble = [&](cd om) {
    Mom mi = moments(T.ti, om); Mom mf = moments(T.tf, om);
    for (int j = 0; j < N; j++) D0[j] = Dval(Mo, Ls[j], mi, &mf, om, &D2[j]);
  };
  cd om = om0;
  vector<cd> u2(N);
  for (int it = 0; it < 80; it++) {
    if (om.imag() < 1e-3) om = cd(om.real(), 1e-3);
    double hh = 1e-6 * (1 + abs(om));
    assemble(om);
    // Normalize the inverse column at the central grid point. The scalar
    // Schur complement vanishes at an even, localized envelope mode.
    auto secular=[&](){
      auto edge=[&](int j,int l){return (D2[j]+D2[clamp(l,0,N-1)])/(2*h*h);};
      auto diag=[&](int j){return D0[j]+edge(j,j-1)+edge(j,j+1);};
      int mid=N/2; cd f=diag(mid);
      for(int step: {-1,1}){
        cd term=0;
        for(int j=(step==1?0:N-1);j!=mid;j+=step) {
          cd a=edge(j,j+step);
          term=a*a/(diag(j)-term);
        }
        f-=term;
      }
      return f;
    };
    cd f=secular(); assemble(om+cd(0,hh)); cd df=(secular()-f)/cd(0,hh);
    cd step=f/df; double lim=0.1*(0.2+abs(om));
    if(abs(step)>lim) step*=lim/abs(step);
    om -= step;
    if (!isfinite(om.real()) || !isfinite(om.imag())) return G;
    if (abs(step) < 1e-9 * (1 + abs(om))) {
      if (om.imag() < GMIN || abs(f)>1e-6) return G;
      // eigenvector via inverse iteration (Thomas algorithm)
      assemble(om);
      vector<cd> a(N), c(N), bb(N), x(N, 1.0), y(N);
      for (int j = 0; j < N; j++) {
        cd dm = (j > 0) ? 0.5 * (D2[j] + D2[j - 1]) : D2[j];
        cd dp = (j < N - 1) ? 0.5 * (D2[j] + D2[j + 1]) : D2[j];
        bb[j] = D0[j] + (dm + dp) / (h * h) + cd(1e-10, 0); c[j] = -dp / (h * h); a[j] = -dm / (h * h);
      }
      for (int pass = 0; pass < 4; pass++) {
        vector<cd> cp(N), dp(N);
        cp[0] = c[0] / bb[0]; dp[0] = x[0] / bb[0];
        for (int j = 1; j < N; j++) { cd m = bb[j] - a[j] * cp[j - 1]; cp[j] = c[j] / m; dp[j] = (x[j] - a[j] * dp[j - 1]) / m; }
        y[N - 1] = dp[N - 1]; for (int j = N - 2; j >= 0; j--) y[j] = dp[j] - cp[j] * y[j + 1];
        double nm = 0; for (auto& v : y) nm = max(nm, abs(v)); for (int j = 0; j < N; j++) x[j] = y[j] / nm;
      }
      double s0 = 0, s1 = 0, s2 = 0, edge = 0; int ne = max(1, N / 20);
      for (int j = 0; j < N; j++) { double p = norm(x[j]); s0 += p; s1 += p * j; s2 += p * j * j; }
      for (int j = 0; j < ne; j++) edge = max(edge, max(abs(x[j]), abs(x[N - 1 - j])));
      double mu = s1 / s0; G.width = sqrt(max(0.0, s2 / s0 - mu * mu)) * h;  // in rho_i
      G.edge = edge; G.ok = true; G.om = om; return G;
    }
  }
  return G;
}

// ---------------- scenarios ----------------
struct Fam { const char* name; double Z, m; int kind; double E[2]; double Ec_over_Te; };
// masses relative to the D-T mean ion (2.5 amu)
static const Fam FAMS[3] = {
  {"alpha_SD", 2, 4.0 / 2.5, 1, {350.0, 175.0}, 32.1},  // 3.5 MeV birth at Ti=10,20 keV
  {"NBI_D_SD", 1, 2.0 / 2.5, 1, {100.0, 50.0}, 16.1},    // 1 MeV D beam at Ti=10,20 keV
  {"ICRH_He3_Maxw", 2, 3.0 / 2.5, 0, {10.0, 30.0}, 0},   // hot minority, T_f/T_i
};
static Species make_fast(int fam, int eidx, double tau_e, int Nv, int Nx) {
  Species s; const Fam& F = FAMS[fam]; s.Z = F.Z; s.m = F.m; s.kind = F.kind;
  if (F.kind == 0) { s.tau = F.E[eidx]; }
  else { s.va = sqrt(2 * F.E[eidx] / s.m); s.vc = sqrt(2 * F.Ec_over_Te * tau_e / s.m); s.dl = 0.05; }
  s.build(Nv, Nx); return s;
}
static Species make_ion(int Nv, int Nx) { Species s; s.Z = 1; s.m = 1; s.tau = 1; s.kind = 0; s.build(Nv, Nx); return s; }

static vector<double> KYS() { vector<double> k; for (int i = 0; i < 24; i++) k.push_back(0.05 + 0.05 * i); return k; }

struct LocPt { int fam, eidx; double nf, RLnf, RLTi, RLne, tau_e, q; };

static string jnum(double x) { if (!isfinite(x)) return "null"; char b[64]; snprintf(b, 64, "%.6g", x); return b; }

struct SpecRes { vector<double> g, wr, qi, qf; double gmax = 0, Qml = 0, chi = 0; };
static SpecRes spectrum(const Model& Mo, const Local& L, const vector<KyTabs>& T, const vector<double>& kys) {
  SpecRes S; cd prev; bool hp = false;
  for (size_t i = 0; i < kys.size(); i++) {
    Root r = most_unstable(Mo, L, T[i], hp ? &prev : nullptr, GMIN);
    double ky = kys[i], dk = 0.05;
    if (r.ok) {
      prev = r.om; hp = true;
      S.g.push_back(r.om.imag()); S.wr.push_back(r.om.real()); S.qi.push_back(r.qi); S.qf.push_back(r.qf);
      S.gmax = max(S.gmax, r.om.imag()); S.chi = max(S.chi, r.om.imag() / (ky * ky));
      S.Qml += dk * (r.qi / ky) * (r.om.imag() / (ky * ky));   // |phi_k|^2 = gamma/ky^3 mixing-length rule
    } else { hp = false; S.g.push_back(0); S.wr.push_back(NAN); S.qi.push_back(0); S.qf.push_back(0); }
  }
  return S;
}
static string spec_json(const SpecRes& S) {
  string o = "{\"gmax\":" + jnum(S.gmax) + ",\"chi_ml\":" + jnum(S.chi) + ",\"Q_ml\":" + jnum(S.Qml) + ",\"gamma\":[";
  for (size_t i = 0; i < S.g.size(); i++) o += (i ? "," : "") + jnum(S.g[i]);
  o += "],\"omega_r\":["; for (size_t i = 0; i < S.wr.size(); i++) o += (i ? "," : "") + jnum(S.wr[i]);
  o += "],\"qi\":["; for (size_t i = 0; i < S.qi.size(); i++) o += (i ? "," : "") + jnum(S.qi[i]);
  o += "],\"qf\":["; for (size_t i = 0; i < S.qf.size(); i++) o += (i ? "," : "") + jnum(S.qf[i]);
  return o + "]}";
}

int main(int argc, char** argv) {
  int task = argc > 1 ? atoi(argv[1]) : 0, ntask = argc > 2 ? atoi(argv[2]) : 16;
  string mode = argc > 3 ? argv[3] : "prod";
  string out = argc > 4 ? argv[4] : ("results_" + to_string(task) + ".json");
  bool smoke = mode == "smoke";
  int NVi = smoke ? 64 : 128, NXi = smoke ? 48 : 96, NVf = smoke ? 128 : 384, NXf = smoke ? 64 : 160;
  vector<double> kys = KYS();
  if (smoke) kys = {0.2, 0.3, 0.4, 0.5};

  if (mode == "test") {
    // ---------- physics checks ----------
    Species ion = make_ion(NVi, NXi);
    printf("ion norm: sumG=%.8f (expect 1)\n", ion.sumG);
    for (int f = 0; f < 3; f++) { Species s = make_fast(f, 0, 1.0, NVf, NXf); double n = 0; for (size_t k = 0; k < s.w.size(); k++) n += s.w[k] * s.F[k];
      printf("fast %s: n=%.6f  1/sumG (T_eff/T_i)=%.3f\n", FAMS[f].name, n, 1 / s.sumG); }
    Model Mo; Mo.ion = ion; Mo.kpar = 0.5 / 1.4;
    // (1) pure ITG vs R/LTi
    for (double rlt : {2.0, 4.0, 6.0, 9.0, 12.0}) {
      Local L{1.0, 1.0, 2.0, rlt, 0, 0, 0, 1}; Mo.has_fast = false;
      KyTabs T; T.ti.build(Mo.ion, 0.3, Mo.kpar); T.tf = T.ti;
      Root r = most_unstable(Mo, L, T, nullptr, GMIN);
      printf("pure ITG R/LT=%5.1f ky=0.3: ok=%d omega=(%.4f,%.4f) qi=%.4g\n", rlt, r.ok, r.om.real(), r.om.imag(), r.qi);
    }
    for (double kp : {0.0, 0.3, 0.5, 0.714}) for (double rlt : {6.0, 9.0}) {
      Model M1 = Mo; M1.kpar = kp; M1.has_fast = false; Local L{1.0, 1.0, 2.0, rlt, 0, 0, 0, 1};
      KyTabs T; T.ti.build(M1.ion, 0.3, kp); T.tf = T.ti;
      Root r = most_unstable(M1, L, T, nullptr, GMIN);
      printf("kpar=%.3f R/LT=%.0f: ok=%d omega=(%.4f,%.4f) qi=%.4g\n", kp, rlt, r.ok, r.om.real(), r.om.imag(), r.qi);
    }
    // (2) species-split invariance: "fast" = copy of thermal ion, kinetic, same gradients
    {
      Mo.has_fast = true; Mo.fast = ion; Local L{1.0, 0.7, 2.0, 9.0, 0.3, 2.0, 9.0, 0};
      KyTabs T; T.ti.build(Mo.ion, 0.3, Mo.kpar); T.tf.build(Mo.fast, 0.3, Mo.kpar);
      Root r = most_unstable(Mo, L, T, nullptr, GMIN);
      Local L0{1.0, 1.0, 2.0, 9.0, 0, 0, 0, 1}; Mo.has_fast = false;
      Root r0 = most_unstable(Mo, L0, T, nullptr, GMIN);
      printf("split invariance: split=(%.6f,%.6f) q=%.5g  single=(%.6f,%.6f) q=%.5g\n", r.om.real(), r.om.imag(), r.qi + r.qf, r0.om.real(), r0.om.imag(), r0.qi);
    }
    // (3) alpha particles: kinetic vs dilution vs adiabatic at ky=0.3
    for (double nf : {0.005, 0.02, 0.05}) {
      Mo.has_fast = true; Mo.fast = make_fast(0, 0, 1.0, NVf, NXf);
      KyTabs T; T.ti.build(Mo.ion, 0.3, Mo.kpar); T.tf.build(Mo.fast, 0.3, Mo.kpar);
      for (int fm = 0; fm < 3; fm++) {
        Local L{1.0, 0, 0, 9.0, nf, 10.0, 0, fm}; qn_fill(L, Mo.fast.Z, 2.0);
        Root r = most_unstable(Mo, L, T, nullptr, GMIN);
        printf("alpha nf=%.3f fmode=%d: omega=(%.4f,%.4f) qi=%.4g qf=%.4g\n", nf, fm, r.om.real(), r.om.imag(), r.qi, r.qf);
      }
    }
    // (4) global with flat gradient profile converges to local as rho*->0
    {
      Mo.has_fast = true; Mo.fast = make_fast(0, 0, 1.0, NVf, NXf);
      Profile P{0, 0, 0.0, 0.5, 0.0, 9.0, 1e9, 0.5, 2.0, 1.0, 1.4}; // uniform R/LTi=9, no fast ions
      KyTabs T; T.ti.build(Mo.ion, 0.3, Mo.kpar); T.tf.build(Mo.fast, 0.3, Mo.kpar);
      Local L = local_at(P, 0.5, 0); qn_fill(L, Mo.fast.Z, P.RLne);
      Root r = most_unstable(Mo, L, T, nullptr, GMIN);
      printf("local uniform: (%.5f,%.5f)\n", r.om.real(), r.om.imag());
      for (double rs : {1 / 50.0, 1 / 200.0, 1 / 800.0}) {
        GRes g = global_mode(Mo, P, 0, T, rs, r.om, 1.0);
        printf("global uniform rho*=%.5f N=%d: ok=%d (%.5f,%.5f) width=%.2f edge=%.2e\n", rs, g.N, g.ok, g.om.real(), g.om.imag(), g.width, g.edge);
      }
      Profile Pb{0, 0, 0.0, 0.5, 3.0, 7.0, 0.1, 0.5, 2.0, 1.0, 1.4}; // gradient bump
      L = local_at(Pb, 0.5, 0); qn_fill(L, Mo.fast.Z, Pb.RLne);
      r = most_unstable(Mo, L, T, nullptr, GMIN);
      printf("local bump peak: (%.5f,%.5f)\n", r.om.real(), r.om.imag());
      for (double rs : {1 / 100.0, 1 / 400.0, 1 / 1600.0}) {
        GRes g = global_mode(Mo, Pb, 0, T, rs, r.om, 1.0);
        printf("global bump rho*=%.5f N=%d: ok=%d (%.5f,%.5f) width=%.2f edge=%.2e\n", rs, g.N, g.ok, g.om.real(), g.om.imag(), g.width, g.edge);
      }
    }
    return 0;
  }

  // ---------------- build work list ----------------
  vector<LocPt> loc;
  vector<double> NF = {0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08}, RLNF = {0, 2, 5, 10, 16, 24}, RLTI = {4, 5, 6.5, 8, 10, 13},
                 RLNE = {0, 2, 4}, TAUE = {1.0, 1.3}, QS = {1.4, 2.0};
  if (smoke) { NF = {0.01, 0.05}; RLNF = {10}; RLTI = {9}; RLNE = {2}; TAUE = {1.0}; QS = {1.4}; }
  for (int f = 0; f < 3; f++) for (int e = 0; e < 2; e++) for (double nf : NF) for (double rn : RLNF) for (double rt : RLTI)
    for (double ne : RLNE) for (double te : TAUE) for (double q : QS) loc.push_back({f, e, nf, rn, rt, ne, te, q});
  vector<Profile> glob;
  vector<double> NF0 = {0.005, 0.02, 0.05}, WF = {0.35, 0.5, 0.8}, G1 = {4.0, 7.0}, WT = {0.08, 0.15};
  if (smoke) { NF0 = {0.05}; WF = {0.5}; G1 = {6.0}; WT = {0.1}; }
  for (int f = 0; f < 3; f++) for (int e = 0; e < 2; e++) for (double nf : NF0) for (double wf : WF) for (double g1 : G1) for (double wt : WT)
    glob.push_back({f, e, nf, wf, 3.0, g1, wt, 0.5, 2.0, 1.0, 1.4});
  vector<double> RHOS = {1 / 100.0, 1 / 200.0, 1 / 400.0, 1 / 800.0, 1 / 1600.0, 1 / 3200.0, 1 / 6400.0};
  vector<double> GKY = {0.15, 0.25, 0.35, 0.5, 0.7};
  if (smoke) { RHOS = {1 / 100.0, 1 / 400.0}; GKY = {0.3}; }

  struct Item { int type, idx; };
  vector<Item> items;
  for (size_t i = 0; i < glob.size(); i++) if ((int)(i % ntask) == task) items.push_back({1, (int)i});
  for (size_t i = 0; i < loc.size(); i++) if ((int)(i % ntask) == task) items.push_back({0, (int)i});
  vector<string> res(items.size());
  int done = 0; double t0 = omp_get_wtime(), tlast = t0;
  Species ion0 = make_ion(NVi, NXi);
  // convergence-check ions (2x grid)
  Species ion2 = make_ion(2 * NVi, 2 * NXi);

  auto flush = [&](bool final) {
    string tmp = out + ".tmp"; FILE* fp = fopen(tmp.c_str(), "w");
    fprintf(fp, "{\"pc\":\"PC-3146\",\"task\":%d,\"ntask\":%d,\"mode\":\"%s\",\"complete\":%s,\"n_items\":%zu,\"n_done\":%d,\"elapsed_s\":%.1f,",
            task, ntask, mode.c_str(), final ? "true" : "false", items.size(), done, omp_get_wtime() - t0);
    fprintf(fp, "\"grid\":{\"ion\":[%d,%d],\"fast\":[%d,%d]},\"ky\":[", NVi, NXi, NVf, NXf);
    for (size_t i = 0; i < kys.size(); i++) fprintf(fp, "%s%g", i ? "," : "", kys[i]);
    fprintf(fp, "],\"global_ky\":[");
    for (size_t i = 0; i < GKY.size(); i++) fprintf(fp, "%s%g", i ? "," : "", GKY[i]);
    fprintf(fp, "],\"items\":[");
    bool first = true;
    for (auto& s : res) if (!s.empty()) { fprintf(fp, "%s%s\n", first ? "" : ",", s.c_str()); first = false; }
    fprintf(fp, "]}\n"); fclose(fp); rename(tmp.c_str(), out.c_str());
  };

#pragma omp parallel for schedule(dynamic, 1)
  for (size_t it = 0; it < items.size(); it++) {
    string o;
    if (items[it].type == 0) {
      const LocPt& p = loc[items[it].idx];
      Model Mo; Mo.ion = ion0; Mo.kpar = 0.5 / p.q; Mo.fast = make_fast(p.fam, p.eidx, p.tau_e, NVf, NXf);
      vector<KyTabs> T(kys.size());
      for (size_t i = 0; i < kys.size(); i++) { T[i].ti.build(Mo.ion, kys[i], Mo.kpar); T[i].tf.build(Mo.fast, kys[i], Mo.kpar); }
      string sp[4];
      for (int fm = 0; fm < 3; fm++) {
        Local L{p.tau_e, 0, 0, p.RLTi, p.nf, p.RLnf, 0, fm}; qn_fill(L, Mo.fast.Z, p.RLne);
        SpecRes S = spectrum(Mo, L, T, kys); sp[fm] = spec_json(S);
      }
      { // pure plasma reference (no fast ions, same R/Lne)
        Model M0 = Mo; M0.has_fast = false; Local L{p.tau_e, 1.0, p.RLne, p.RLTi, 0, 0, 0, 1};
        SpecRes S = spectrum(M0, L, T, kys); sp[3] = spec_json(S);
      }
      char hd[512];
      snprintf(hd, 512, "{\"type\":\"local\",\"fam\":\"%s\",\"E_or_Tf_over_Ti\":%g,\"nf\":%g,\"RLnf\":%g,\"RLTi\":%g,\"RLne\":%g,\"tau_e\":%g,\"q\":%g,",
               FAMS[p.fam].name, FAMS[p.fam].E[p.eidx], p.nf, p.RLnf, p.RLTi, p.RLne, p.tau_e, p.q);
      o = string(hd) + "\"kinetic\":" + sp[0] + ",\"dilution\":" + sp[1] + ",\"adiabatic\":" + sp[2] + ",\"pure\":" + sp[3];
      // convergence check on every 8th point at ky=0.3-ish: doubled velocity grids
      if (items[it].idx % 8 == 0) {
        size_t ik = min<size_t>(5, kys.size() - 1);
        Model M2 = Mo; M2.ion = ion2; M2.fast = make_fast(p.fam, p.eidx, p.tau_e, 2 * NVf, 2 * NXf);
        KyTabs T2; T2.ti.build(M2.ion, kys[ik], M2.kpar); T2.tf.build(M2.fast, kys[ik], M2.kpar);
        Local L{p.tau_e, 0, 0, p.RLTi, p.nf, p.RLnf, 0, 0}; qn_fill(L, Mo.fast.Z, p.RLne);
        Root r1 = most_unstable(Mo, L, T[ik], nullptr, GMIN), r2 = most_unstable(M2, L, T2, nullptr, GMIN);
        o += ",\"conv\":{\"ky\":" + jnum(kys[ik]) + ",\"g1\":" + jnum(r1.ok ? r1.om.imag() : 0) + ",\"g2\":" + jnum(r2.ok ? r2.om.imag() : 0) +
             ",\"w1\":" + jnum(r1.ok ? r1.om.real() : NAN) + ",\"w2\":" + jnum(r2.ok ? r2.om.real() : NAN) + "}";
      }
      o += "}";
    } else {
      const Profile& P = glob[items[it].idx];
      Model Mo; Mo.ion = ion0; Mo.kpar = 0.5 / P.q; Mo.fast = make_fast(P.fam, P.eidx, P.tau_e, NVf, NXf);
      char hd[512];
      snprintf(hd, 512, "{\"type\":\"global\",\"fam\":\"%s\",\"E_or_Tf_over_Ti\":%g,\"nf0\":%g,\"wf\":%g,\"g0\":%g,\"g1\":%g,\"wT\":%g,\"r0\":%g,\"RLne\":%g,\"tau_e\":%g,\"q\":%g,\"aspect\":%g,\"rho_star\":[",
               FAMS[P.fam].name, FAMS[P.fam].E[P.eidx], P.nf0, P.wf, P.g0, P.g1, P.wT, P.r0, P.RLne, P.tau_e, P.q, ASPECT);
      o = hd; for (size_t i = 0; i < RHOS.size(); i++) o += (i ? "," : "") + jnum(RHOS[i]);
      o += "],\"modes\":[";
      bool firstm = true;
      for (size_t ik = 0; ik < GKY.size(); ik++) {
        KyTabs T; T.ti.build(Mo.ion, GKY[ik], Mo.kpar); T.tf.build(Mo.fast, GKY[ik], Mo.kpar);
        for (int fm : {0, 1}) {
          // local radial scan of gamma
          string lr = "["; double gbest = 0; cd ombest; bool okb = false; cd prev; bool hp = false;
          for (int ir = 0; ir <= 40; ir++) {
            double r = P.r0 - 0.2 + 0.01 * ir;
            Local L = local_at(P, r, fm); qn_fill(L, Mo.fast.Z, P.RLne);
            Root rr = most_unstable(Mo, L, T, hp ? &prev : nullptr, GMIN);
            if (rr.ok) { prev = rr.om; hp = true; } else hp = false;
            lr += (ir ? "," : "") + string("[") + jnum(r) + "," + jnum(rr.ok ? rr.om.real() : NAN) + "," + jnum(rr.ok ? rr.om.imag() : 0) + "]";
            if (rr.ok && rr.om.imag() > gbest) { gbest = rr.om.imag(); ombest = rr.om; okb = true; }
          }
          lr += "]";
          string gl = "[";
          for (size_t is = 0; is < RHOS.size(); is++) {
            GRes best;
            if (okb) for (double sc : {1.0, 0.85, 0.6}) {
              GRes g = global_mode(Mo, P, fm, T, RHOS[is], cd(ombest.real(), sc * ombest.imag()), 0.5);
              if (g.ok && g.edge < 1e-3 && (!best.ok || g.om.imag() > best.om.imag())) best = g;
            }
            gl += (is ? "," : "") + string("{\"ok\":") + (best.ok ? "true" : "false") + ",\"wr\":" + jnum(best.ok ? best.om.real() : NAN) +
                  ",\"g\":" + jnum(best.ok ? best.om.imag() : 0) + ",\"width\":" + jnum(best.width) + ",\"edge\":" + jnum(best.edge) + ",\"N\":" + to_string(best.N) + "}";
          }
          gl += "]";
          o += string(firstm ? "" : ",") + "{\"ky\":" + jnum(GKY[ik]) + ",\"fmode\":\"" + (fm == 0 ? "kinetic" : "dilution") + "\",\"local_gmax\":" + jnum(gbest) +
               ",\"local_wr\":" + jnum(okb ? ombest.real() : NAN) + ",\"local_radial\":" + lr + ",\"global\":" + gl + "}";
          firstm = false;
        }
      }
      o += "]}";
    }
#pragma omp critical
    {
      res[it] = o; done++;
      double now = omp_get_wtime();
      if (now - tlast > 600) { flush(false); tlast = now; fprintf(stderr, "[%.0fs] %d/%zu\n", now - t0, done, items.size()); }
    }
  }
  flush(true);
  fprintf(stderr, "done %zu items in %.1fs\n", items.size(), omp_get_wtime() - t0);
  return 0;
}
