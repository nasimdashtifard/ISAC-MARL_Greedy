// cf_marl_env.cc  — minimal MARL/ISAC socket env (fast config)
// Build:
//   g++ cf_marl_env.cc -o cf_marl_env \
//     $(pkg-config --cflags --libs libns3.35-core libns3.35-network libns3.35-mobility) \
//     -ljsoncpp -lgsl -lgslcblas
//
// Runs as a TCP server on 127.0.0.1:5555. Writes env_metrics.csv.
//
// This is a synthetic-yet-consistent ISAC toy that mimics clustering + LP-MMSE-ish SE,
// adds sensing with a cosine lobe, and supports per-AP alpha decisions.

#include <bits/stdc++.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>

#if __has_include(<json/json.h>)
  #include <json/json.h>
#elif __has_include(<jsoncpp/json/json.h>)
  #include <jsoncpp/json/json.h>
#else
  #error "jsoncpp headers not found (json/json.h or jsoncpp/json/json.h)"
#endif

using namespace std;

// ---------------- fast experiment knobs ----------------
static int    L = 24;          // APs (reduced for speed)
static int    K = 60;          // UEs
static int    Phi = 10;        // candidate UEs per AP in feature row
static int    N = 4;           // UEs per AP action (mask picks N of Phi)
static int    STEPS = 60;      // episode length (reduced for speed)
static double noiseVar = 1e-3; // comm noise
static double senseNoise = 1e-2; // sensing clutter
static double alphaMM = 0.1;   // soft interference fudge (LP-MMSE-ish)
static double cI = 0.02;       // small cross interference factor
static double w_c = 0.5;       // comm weight
static double w_s = 0.5;       // sensing weight
// --------------------------------------------------------

// alpha bins for per-AP power split decisions
static const double AlphaBins[4] = {0.2, 0.4, 0.6, 0.8};

static std::mt19937_64 rng(12345);
static std::uniform_real_distribution<double> U01(0.0,1.0);
static std::normal_distribution<double> N01(0.0,1.0);

static double clip(double x, double lo, double hi){ return std::max(lo,std::min(hi,x)); }
static double radwrap(double x){
  while (x < -M_PI) x += 2*M_PI;
  while (x >  M_PI) x -= 2*M_PI;
  return x;
}

// generate random beta (large-scale) [L][K]
static vector<vector<double>> genBeta(int L, int K){
  vector<vector<double>> b(L, vector<double>(K));
  for(int l=0;l<L;l++) for(int k=0;k<K;k++){
    double d = 0.5 + U01(rng);          // pseudo distance 0.5..1.5
    double sh = exp(0.2*N01(rng));      // lognormal shadowing
    b[l][k] = sh / (d*d);               // 1/d^2 w/ shadowing
  }
  return b;
}

// make a per-AP candidate list of Phi users (top by beta)
static vector<vector<int>> topPhiByBeta(const vector<vector<double>>& beta, int Phi){
  int L = (int)beta.size(), K = (int)beta[0].size();
  vector<vector<int>> cand(L);
  for(int l=0;l<L;l++){
    vector<pair<double,int>> v; v.reserve(K);
    for(int k=0;k<K;k++) v.push_back({beta[l][k], k});
    nth_element(v.begin(), v.begin()+Phi, v.end(),
                [](auto &a, auto &b){return a.first>b.first;});
    v.resize(Phi);
    sort(v.begin(), v.end(), [](auto&a, auto&b){return a.first>b.first;});
    cand[l].reserve(Phi);
    for(auto &p: v) cand[l].push_back(p.second);
  }
  return cand;
}

// SE per UE using rough LP-MMSE-ish SINR
static vector<double> ComputeSE_LPmmse(const vector<vector<int>>& D,
                                       const vector<vector<double>>& beta,
                                       const vector<int>& alpha_idx)
{
  int L = (int)beta.size(), K = (int)beta[0].size();
  vector<vector<int>> servingAps(K);
  for (int l=0;l<L;++l) for(int ue: D[l]) servingAps[ue].push_back(l);

  vector<double> se(K, 0.0);
  for (int k=0;k<K;++k){
    double S=0.0;
    for (int l: servingAps[k]) {
      double alpha_l = AlphaBins[ alpha_idx[l] ];
      S += alpha_l * beta[l][k];
    }
    double I=0.0;
    for (int j=0;j<K;++j) if (j!=k){
      for (int l: servingAps[j]){
        double alpha_l = AlphaBins[ alpha_idx[l] ];
        I += cI * alpha_l * beta[l][k];
      }
    }
    double sinr = S / (alphaMM + I + noiseVar + 1e-12);
    se[k] = log2(1.0 + sinr);
  }
  return se;
}

// wire: len-prefixed JSON
static bool SendJson(int fd, const Json::Value& v){
  Json::StreamWriterBuilder b; b["indentation"] = "";
  string s = Json::writeString(b, v);
  uint32_t n = htonl((uint32_t)s.size());
  if (send(fd, &n, 4, 0) != 4) return false;
  if (send(fd, s.data(), s.size(), 0) != (ssize_t)s.size()) return false;
  return true;
}
static bool RecvJson(int fd, Json::Value& out){
  uint32_t nbe;
  ssize_t r = recv(fd, &nbe, 4, MSG_WAITALL);
  if (r != 4) return false;
  uint32_t n = ntohl(nbe);
  string buf(n, '\0');
  r = recv(fd, buf.data(), n, MSG_WAITALL);
  if (r != (ssize_t)n) return false;
  Json::CharReaderBuilder rb;
  string errs;
  std::istringstream is(buf);
  return Json::parseFromStream(rb, is, &out, &errs);
}

// simple sensing surrogate
struct SensingCtx {
  vector<double> apAngle;   // per AP boresight
  double theta_t;           // target angle
};
static SensingCtx makeSensingCtx(int L){
  SensingCtx c;
  c.apAngle.resize(L);
  for (int l=0;l<L;l++){
    c.apAngle[l] = -M_PI/2 + (M_PI * (double)l/(double)(L-1)); // -90..+90 deg
  }
  c.theta_t = -M_PI/3 + U01(rng)*(2*M_PI/3); // drift region
  return c;
}
static void driftTarget(SensingCtx& c){
  c.theta_t = radwrap(c.theta_t + 0.01 * N01(rng));
}
static double g_look(double apAng, double theta_t){
  double d = fabs(radwrap(apAng - theta_t));
  return std::max(0.0, cos(d)); // 0..1
}

int main(){
  ios::sync_with_stdio(false);
  cin.tie(nullptr);

  const char* modeEnv = getenv("CF_MODE");
  string mode = modeEnv? modeEnv : "rl";

  const char* alphaEnv = getenv("CF_ALPHA");
  double fixedAlpha = alphaEnv? atof(alphaEnv) : 0.6;
  int fixedAlphaIdx = 2;
  if (fixedAlpha<=0.3) fixedAlphaIdx=0;
  else if (fixedAlpha<=0.5) fixedAlphaIdx=1;
  else if (fixedAlpha<=0.7) fixedAlphaIdx=2;
  else fixedAlphaIdx=3;

  fprintf(stderr, "[ns3] Starting MARL env (LP-MMSE/ISAC), mode=%s ...\n", mode.c_str());

  // TCP listen
  int s = socket(AF_INET, SOCK_STREAM, 0);
  int opt=1; setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
  sockaddr_in a{}; a.sin_family=AF_INET; a.sin_port=htons(5555);
  inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
  bind(s, (sockaddr*)&a, sizeof(a));
  listen(s, 1);
  fprintf(stderr, "[ns3] Listening on 127.0.0.1:5555 ...\n");

  int cfd = accept(s, nullptr, nullptr);
  if (cfd<0){ perror("accept"); return 1; }
  fprintf(stderr, "[ns3] Agent connected.\n");

  // episode random scene
  auto beta = genBeta(L,K);
  auto cand = topPhiByBeta(beta, Phi);
  auto sense = makeSensingCtx(L);

  // open CSV (write header immediately once)
  FILE* f = fopen("env_metrics.csv", "w");
  fprintf(f, "episode,step,sumSE,sumSense,meanSE,maxSE,servedUEs\n");
  fflush(f);

  // ---- episode loop ----
  for (int t=0;t<STEPS;t++){
    // Build state rows per AP: [Phi beta(l,cand[k]), dens, load] + sensing features
    // Here dens/load are simple proxies; sensing features: g_look, r_prior (slow)
    Json::Value msg(Json::objectValue);
    msg["type"] = "state";
    Json::Value S(Json::arrayValue);

    // global light stats
    double dens = (double)K / (double)L;
    static double r_prior = 0.5; // slow varying prior
    r_prior = clip(0.99*r_prior + 0.01 * U01(rng), 0.0, 1.0);

    for (int l=0;l<L;l++){
      Json::Value row(Json::arrayValue);
      for (int i=0;i<Phi;i++){
        int ue = cand[l][i];
        row.append(beta[l][ue]);               // Phi betas
      }
      row.append(dens);                        // +1
      row.append((double)(N)/ (double)(Phi));  // load proxy +1

      // sensing features (2)
      row.append(g_look(sense.apAngle[l], sense.theta_t)); // g_look
      row.append(r_prior);

      S.append(row);
    }
    msg["states"] = S;

    if (!SendJson(cfd, msg)) break;

    // receive action
    Json::Value act;
    if (!RecvJson(cfd, act)) break;
    if (act["type"].asString()!="action") break;

    // parse masks
    vector<vector<int>> D(L);
    if (act.isMember("actions")){
      auto A = act["actions"];
      for (int l=0;l<L;l++){
        for (int i=0;i<Phi;i++){
          if (A[(Json::ArrayIndex)l][(Json::ArrayIndex)i].asInt()!=0){
            D[l].push_back( cand[l][i] );
          }
        }
        // ensure N picks
        while((int)D[l].size() > N) D[l].pop_back();
        while((int)D[l].size() < N) D[l].push_back( cand[l][ (int)D[l].size() ] );
      }
    } else {
      // fallback greedy
      for (int l=0;l<L;l++){
        for (int i=0;i<N;i++) D[l].push_back(cand[l][i]);
      }
    }

    // parse per-AP alpha bins
    vector<int> alpha_idx(L, fixedAlphaIdx);
    if (act.isMember("alpha_idx")){
      auto A = act["alpha_idx"];
      for(int l=0;l<L;l++){
        int idx = A[(Json::ArrayIndex)l].asInt();
        alpha_idx[l] = max(0,min(3,idx));
      }
    } else if (mode=="comm_greedy" || mode=="greedy"){
      // if no alpha provided, use fixed
      for(int l=0;l<L;l++) alpha_idx[l]=fixedAlphaIdx;
    }

    // optionally override masks/alpha for baseline modes
    if (mode=="greedy" || mode=="comm_greedy"){
      // comm-greedy masks: top-N by beta
      for (int l=0;l<L;l++){
        D[l].clear();
        for (int i=0;i<N;i++) D[l].push_back( cand[l][i] );
        alpha_idx[l]=fixedAlphaIdx; // e.g., 0.6
      }
    } else if (mode=="sense_greedy"){
      // sense-greedy masks: top-N by g_look (from state features: last-2 indexes)
      // here approximate by taking first Phi UEs but weighting rewards by g_look; alpha small
      for (int l=0;l<L;l++){
        D[l].clear();
        // still pick comm candidates but alpha small
        for (int i=0;i<N;i++) D[l].push_back( cand[l][i] );
        alpha_idx[l]=0; // 0.2
      }
    }

    // compute comm SE per UE
    auto seUE = ComputeSE_LPmmse(D, beta, alpha_idx);

    // aggregate comm stats per AP for rewards
    vector<double> seAP(L, 0.0);
    for (int l=0;l<L;l++){
      for (int ue: D[l]) seAP[l] += seUE[ue];
    }

    // sensing scores per AP
    vector<double> senseAP(L, 0.0);
    for (int l=0;l<L;l++){
      double alpha = AlphaBins[ alpha_idx[l] ];
      double gl = g_look(sense.apAngle[l], sense.theta_t);
      double snr_sense = (1.0 - alpha) * gl / senseNoise;
      double S = snr_sense / (1.0 + snr_sense); // 0..1 bounded utility
      senseAP[l] = S;
    }

    // rewards per AP
    Json::Value fb(Json::objectValue); fb["type"]="feedback";
    Json::Value R(Json::arrayValue);
    for (int l=0;l<L;l++){
      double r = w_c * seAP[l] + w_s * senseAP[l];
      // mild penalties can be added here if needed
      R.append(r);
    }
    fb["rewards"] = R;
    if (!SendJson(cfd, fb)) break;

    // logging
    double sumSE=0, meanSE=0, maxSE=0, sumSense=0;
    int served=0;
    for (int k=0;k<K;k++){
      sumSE += seUE[k];
      meanSE += seUE[k];
      maxSE = max(maxSE, seUE[k]);
      if (seUE[k] > 1e-6) served++;
    }
    meanSE /= (double)K;
    for (int l=0;l<L;l++) sumSense += senseAP[l];

    fprintf(f, "%d,%d,%.6f,%.6f,%.6f,%.6f,%d\n",
            0, t, sumSE, sumSense, meanSE, maxSE, served);
    if ((t%10)==0) fflush(f);

    // drift target a bit
    driftTarget(sense);
  }

  // end episode
  Json::Value end; end["type"]="episode_end"; SendJson(cfd, end);
  fclose(f);
  close(cfd); close(s);
  return 0;
}

