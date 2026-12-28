// Fast 1v1 Catan engine for self-play: Colonist 1v1 rules (15 VP, discard above 9,
// friendly robber below 3 public VP, balanced dice, bank and port trades only).
// Plain C ABI, loaded with ctypes. Written for this repository from the published rules.
//
// Ids are the repository's own (catan_engine.board): 19 hexes, 54 nodes, 72 edges.
// Resources are 0..4 = lumber, brick, wool, grain, ore. Development cards are
// 0..4 = knight, victory point, road building, year of plenty, monopoly.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

typedef int8_t i8;
typedef uint8_t u8;

static const int NA = 249;
enum { A_SETTLE = 0, A_CITY = 54, A_ROAD = 108, A_ROBBER = 180, A_ROLL = 199, A_END = 200, A_BUY = 201,
       A_KNIGHT = 202, A_RB = 203, A_YOP = 204, A_MONO = 219, A_TRADE = 224, A_DISCARD = 244 };
enum { SETUP_SETTLE, SETUP_ROAD, PRE_ROLL, MAIN, DISCARD, ROBBER, FREE_ROAD, OVER };
enum { KNIGHT, VP, RB, YOP, MONO };
static const int DECK0[5] = {14, 5, 2, 2, 2};
static const int COST[4][5] = {{1, 1, 0, 0, 0}, {1, 1, 1, 1, 0}, {0, 0, 0, 2, 3}, {0, 0, 1, 1, 1}};

static int tile_node[19][6], edge_node[72][2], node_edge[54][3], node_adj[54][3], node_tile[54][3];
static int port_edge[10][9][2], pair_a[15], pair_b[15];
static i8 tile_adj[19][19];

struct Rng {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    int below(int n) { return (int)(((unsigned __int128)next() * (uint64_t)n) >> 64); }
    double unit() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

struct Game {
    Rng rng;
    i8 tres[19], tnum[19], port[54];               // port: 0 none, 1..5 = resource + 1, 6 = any
    i8 robber, owner[54], level[54], road[72];     // owner and road: -1 or seat
    i8 res[2][5], held[2][5], fresh[2][5], played[2][5], deck[5];
    i8 settle_left[2], city_left[2], road_left[2], road_len[2], lr, la;
    i8 phase, cur, turn_seat, first, step, setup_node, free_roads, owe[2], dev_used, rolled, robber_back;
    i8 last_roll, winner;
    i8 dice_left[11], dice_cards, recent[5], recent_n, streak_seat, streak_len;
    int16_t sevens[2];
    int16_t turn;
    int32_t moves;
};

static int hand_size(const Game& g, int p) { int n = 0; for (int r = 0; r < 5; r++) n += g.res[p][r]; return n; }
static int bank(const Game& g, int r) { return 19 - g.res[0][r] - g.res[1][r]; }
static int public_vp(const Game& g, int p) {
    return (5 - g.settle_left[p]) + 2 * (4 - g.city_left[p]) + 2 * (g.lr == p) + 2 * (g.la == p);
}
static int total_vp(const Game& g, int p) { return public_vp(g, p) + g.held[p][VP] + g.fresh[p][VP]; }
static bool can_pay(const Game& g, int p, int what) {
    for (int r = 0; r < 5; r++) if (g.res[p][r] < COST[what][r]) return false;
    return true;
}
static void pay(Game& g, int p, int what) { for (int r = 0; r < 5; r++) g.res[p][r] -= COST[what][r]; }

// --- Balanced dice, as Colonist published them: a 36-card deck without replacement, reshuffled
// below 13 cards, recent totals made rarer, sevens evened out between the players.
static void roll_weights(const Game& g, int p, double* w) {
    static const int full[11] = {1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1};
    bool fresh = g.dice_cards < 13;
    double cards = fresh ? 36 : g.dice_cards;
    for (int i = 0; i < 11; i++) {
        int seen = 0;
        for (int k = 0; k < g.recent_n; k++) seen += g.recent[k] == i + 2;
        w[i] = std::max(0.0, (fresh ? full[i] : g.dice_left[i]) / cards * (1.0 - 0.34 * seen));
    }
    // Both players count once the second has rolled.
    int players = (g.turn >= 2) ? 2 : 1, all = players == 2 ? g.sevens[0] + g.sevens[1] : g.sevens[p];
    double even = 1.0;
    if (all >= players) { double ideal = 1.0 / players; even = 1.0 + (ideal - (double)g.sevens[p] / all) / ideal; }
    double streak = 0.4 * g.streak_len * (g.streak_seat == p ? -1 : 1);
    w[5] *= std::min(2.0, std::max(0.0, even + streak));
    double sum = 0;
    for (int i = 0; i < 11; i++) sum += w[i];
    if (sum <= 0) { for (int i = 0; i < 11; i++) w[i] = (fresh ? full[i] : g.dice_left[i]) / cards; return; }
    for (int i = 0; i < 11; i++) w[i] /= sum;
}
static void note_roll(Game& g, int p, int total) {
    static const i8 full[11] = {1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1};
    if (g.dice_cards < 13) { memcpy(g.dice_left, full, 11); g.dice_cards = 36; }
    g.dice_left[total - 2]--; g.dice_cards--;
    if (g.recent_n == 5) { memmove(g.recent, g.recent + 1, 4); g.recent[4] = (i8)total; }
    else g.recent[g.recent_n++] = (i8)total;
    if (total == 7) {
        g.sevens[p]++;
        if (g.streak_seat == p) g.streak_len++; else { g.streak_seat = (i8)p; g.streak_len = 1; }
    }
}

// --- Longest road ---
static int road_dfs(const Game& g, int p, int node, uint64_t* used) {
    int best = 0;
    for (int k = 0; k < 3; k++) {
        int e = node_edge[node][k];
        if (e < 0 || g.road[e] != p || (used[e >> 6] >> (e & 63) & 1)) continue;
        int to = edge_node[e][0] == node ? edge_node[e][1] : edge_node[e][0];
        used[e >> 6] |= 1ull << (e & 63);
        int len = 1 + ((g.owner[to] >= 0 && g.owner[to] != p) ? 0 : road_dfs(g, p, to, used));
        used[e >> 6] &= ~(1ull << (e & 63));
        best = std::max(best, len);
    }
    return best;
}
static int longest(const Game& g, int p) {
    int best = 0;
    for (int n = 0; n < 54; n++) {
        bool mine = false;
        for (int k = 0; k < 3; k++) mine |= node_edge[n][k] >= 0 && g.road[node_edge[n][k]] == p;
        if (!mine) continue;
        uint64_t used[2] = {0, 0};
        best = std::max(best, road_dfs(g, p, n, used));
    }
    return best;
}
static void update_road_award(Game& g) {
    int a = g.road_len[0], b = g.road_len[1], top = std::max(a, b);
    if (g.lr >= 0 && g.road_len[g.lr] == top && top >= 5) return;
    if (top < 5) g.lr = -1;
    else if (a != b) g.lr = a > b ? 0 : 1;
    else g.lr = -1;
}
static void check_win(Game& g) {
    if (g.winner < 0 && total_vp(g, g.turn_seat) >= 15) { g.winner = g.turn_seat; g.phase = OVER; }
}

// --- Placement tests ---
static bool open_site(const Game& g, int n) {
    if (g.owner[n] >= 0) return false;
    for (int k = 0; k < 3; k++) if (node_adj[n][k] >= 0 && g.owner[node_adj[n][k]] >= 0) return false;
    return true;
}
static bool touches_road(const Game& g, int p, int n) {
    for (int k = 0; k < 3; k++) if (node_edge[n][k] >= 0 && g.road[node_edge[n][k]] == p) return true;
    return false;
}
static bool road_ok(const Game& g, int p, int e) {
    if (g.road[e] >= 0) return false;
    for (int s = 0; s < 2; s++) {
        int n = edge_node[e][s];
        if (g.owner[n] == p) return true;
        if (g.owner[n] < 0 && touches_road(g, p, n)) return true;
    }
    return false;
}
static bool any_road(const Game& g, int p) {
    if (!g.road_left[p]) return false;
    for (int e = 0; e < 72; e++) if (road_ok(g, p, e)) return true;
    return false;
}
static int rate(const Game& g, int p, int r) {
    int best = 4;
    for (int n = 0; n < 54; n++) if (g.owner[n] == p && g.port[n]) {
        if (g.port[n] == 6) best = std::min(best, 3);
        else if (g.port[n] == r + 1) best = 2;
    }
    return best;
}
static bool guarded(const Game& g, int p) { return public_vp(g, p) <= 2; }
static bool robber_ok(const Game& g, int t) {
    if (t == g.robber) return false;
    for (int k = 0; k < 6; k++) { int o = g.owner[tile_node[t][k]]; if (o >= 0 && guarded(g, o)) return false; }
    return true;
}

static int legal(const Game& g, u8* m) {
    memset(m, 0, NA);
    int p = g.cur, n = 0;
    auto on = [&](int a) { m[a] = 1; n++; };
    if (g.phase == OVER) return 0;
    if (g.phase == SETUP_SETTLE) { for (int i = 0; i < 54; i++) if (open_site(g, i)) on(A_SETTLE + i); return n; }
    if (g.phase == SETUP_ROAD) {
        for (int k = 0; k < 3; k++) { int e = node_edge[g.setup_node][k]; if (e >= 0 && g.road[e] < 0) on(A_ROAD + e); }
        return n;
    }
    if (g.phase == DISCARD) { for (int r = 0; r < 5; r++) if (g.res[p][r]) on(A_DISCARD + r); return n; }
    if (g.phase == ROBBER) {
        for (int t = 0; t < 19; t++) if (robber_ok(g, t)) on(A_ROBBER + t);
        if (!n) for (int t = 0; t < 19; t++) if (t != g.robber) on(A_ROBBER + t);   // everywhere is protected
        return n;
    }
    if (g.phase == FREE_ROAD) { for (int e = 0; e < 72; e++) if (road_ok(g, p, e)) on(A_ROAD + e); return n; }
    if (!g.dev_used) {
        const i8* h = g.held[p];
        if (h[KNIGHT]) on(A_KNIGHT);
        if (h[RB] && any_road(g, p)) on(A_RB);
        if (h[YOP]) for (int i = 0; i < 15; i++) {
            int a = pair_a[i], b = pair_b[i];
            if (a == b ? bank(g, a) >= 2 : (bank(g, a) >= 1 && bank(g, b) >= 1)) on(A_YOP + i);
        }
        if (h[MONO]) for (int r = 0; r < 5; r++) on(A_MONO + r);
    }
    if (g.phase == PRE_ROLL) { on(A_ROLL); return n; }
    on(A_END);
    if (g.road_left[p] && can_pay(g, p, 0)) for (int e = 0; e < 72; e++) if (road_ok(g, p, e)) on(A_ROAD + e);
    if (g.settle_left[p] && can_pay(g, p, 1))
        for (int i = 0; i < 54; i++) if (open_site(g, i) && touches_road(g, p, i)) on(A_SETTLE + i);
    if (g.city_left[p] && can_pay(g, p, 2))
        for (int i = 0; i < 54; i++) if (g.owner[i] == p && g.level[i] == 1) on(A_CITY + i);
    int cards = 0;
    for (int d = 0; d < 5; d++) cards += g.deck[d];
    if (cards && can_pay(g, p, 3)) on(A_BUY);
    for (int r = 0; r < 5; r++) if (g.res[p][r] >= 2 && g.res[p][r] >= rate(g, p, r))
        for (int k = 0, i = 0; k < 5; k++) if (k != r) { if (bank(g, k) > 0) on(A_TRADE + 4 * r + i); i++; }
    return n;
}

static void enter_after_dev(Game& g) { g.phase = g.rolled ? MAIN : PRE_ROLL; }
static void payout(Game& g, int total) {
    int owed[2][5] = {{0}};
    for (int t = 0; t < 19; t++) if (g.tnum[t] == total && g.tres[t] >= 0)
        for (int k = 0; k < 6; k++) {
            int n = tile_node[t][k], o = g.owner[n];
            if (o >= 0 && t != g.robber) owed[o][g.tres[t]] += g.level[n];
        }
    for (int r = 0; r < 5; r++) {
        int have = bank(g, r), a = owed[0][r], b = owed[1][r];
        if (a + b > have && a && b) continue;
        g.res[0][r] += std::min(a, have); g.res[1][r] += std::min(b, have);
    }
}

// chance: -1 draws from the game's own stream; otherwise the roll total, stolen resource or drawn card.
static void apply(Game& g, int a, int chance) {
    int p = g.cur;
    g.moves++;
    if (a < A_CITY) {
        int n = a;
        g.owner[n] = (i8)p; g.level[n] = 1; g.settle_left[p]--;
        if (g.phase == SETUP_SETTLE) {
            g.setup_node = (i8)n;
            if (g.step >= 4) for (int k = 0; k < 3; k++) {
                int t = node_tile[n][k];
                if (t >= 0 && g.tres[t] >= 0) g.res[p][g.tres[t]]++;
            }
            g.step++; g.phase = SETUP_ROAD;
            return;
        }
        pay(g, p, 1);
        int q = 1 - p;   // a settlement can cut the opponent's road
        g.road_len[q] = (i8)longest(g, q); g.road_len[p] = (i8)longest(g, p);
        update_road_award(g); check_win(g);
    } else if (a < A_ROAD) {
        int n = a - A_CITY;
        g.level[n] = 2; g.city_left[p]--; g.settle_left[p]++;
        pay(g, p, 2); check_win(g);
    } else if (a < A_ROBBER) {
        int e = a - A_ROAD;
        g.road[e] = (i8)p; g.road_left[p]--;
        g.road_len[p] = (i8)longest(g, p);
        if (g.phase == SETUP_ROAD) {
            g.step++;
            if (g.step == 8) { g.cur = g.turn_seat = g.first; g.phase = PRE_ROLL; }
            else { g.cur = (g.step == 2 || g.step == 4) ? 1 - g.first : g.first; g.phase = SETUP_SETTLE; }
            return;
        }
        update_road_award(g);
        if (g.phase == FREE_ROAD) {
            if (--g.free_roads <= 0 || !any_road(g, p)) { g.free_roads = 0; enter_after_dev(g); }
        } else pay(g, p, 0);
        check_win(g);
    } else if (a < A_ROLL) {
        int t = a - A_ROBBER, q = 1 - p, cards = hand_size(g, q);
        bool there = false;
        g.robber = (i8)t;
        for (int k = 0; k < 6; k++) there |= g.owner[tile_node[t][k]] == q;
        if (there && cards) {
            int r = chance;
            if (r < 0) { int k = g.rng.below(cards); for (r = 0; k >= g.res[q][r]; r++) k -= g.res[q][r]; }
            g.res[q][r]--; g.res[p][r]++;
        }
        enter_after_dev(g);
    } else if (a == A_ROLL) {
        int total = chance;
        if (total < 0) {
            double w[11], u = g.rng.unit();
            roll_weights(g, p, w);
            int i = 0, last = 0;
            for (i = 0; i < 11; i++) { if (w[i] > 0) last = i; if ((u -= w[i]) < 0) break; }
            total = (i < 11 ? i : last) + 2;
        }
        note_roll(g, p, total);
        g.rolled = 1; g.last_roll = (i8)total;
        if (total != 7) { payout(g, total); g.phase = MAIN; return; }
        for (int s = 0; s < 2; s++) { int h = hand_size(g, s); g.owe[s] = h > 9 ? h / 2 : 0; }
        if (g.owe[0] || g.owe[1]) { g.phase = DISCARD; g.cur = g.owe[0] ? 0 : 1; }
        else g.phase = ROBBER;
    } else if (a == A_END) {
        for (int d = 0; d < 5; d++) { g.held[p][d] += g.fresh[p][d]; g.fresh[p][d] = 0; }
        g.dev_used = g.rolled = 0; g.turn++;
        g.cur = g.turn_seat = 1 - p; g.phase = PRE_ROLL;
        check_win(g);
    } else if (a == A_BUY) {
        pay(g, p, 3);
        int d = chance, cards = 0;
        if (d < 0) {
            for (int i = 0; i < 5; i++) cards += g.deck[i];
            int k = g.rng.below(cards);
            for (d = 0; k >= g.deck[d]; d++) k -= g.deck[d];
        }
        g.deck[d]--; g.fresh[p][d]++;
        check_win(g);
    } else if (a == A_KNIGHT) {
        g.held[p][KNIGHT]--; g.played[p][KNIGHT]++; g.dev_used = 1;
        int mine = g.played[p][KNIGHT];
        if (mine >= 3 && g.la != p && (g.la < 0 || mine > g.played[1 - p][KNIGHT])) g.la = (i8)p;
        g.phase = ROBBER; check_win(g);
    } else if (a == A_RB) {
        g.held[p][RB]--; g.played[p][RB]++; g.dev_used = 1;
        g.free_roads = 2; g.phase = FREE_ROAD;
    } else if (a < A_MONO) {
        int i = a - A_YOP;
        g.held[p][YOP]--; g.played[p][YOP]++; g.dev_used = 1;
        g.res[p][pair_a[i]]++; g.res[p][pair_b[i]]++;
    } else if (a < A_TRADE) {
        int r = a - A_MONO;
        g.held[p][MONO]--; g.played[p][MONO]++; g.dev_used = 1;
        g.res[p][r] += g.res[1 - p][r]; g.res[1 - p][r] = 0;
    } else if (a < A_DISCARD) {
        int r = (a - A_TRADE) / 4, i = (a - A_TRADE) % 4, to = i + (i >= r);
        g.res[p][r] -= (i8)rate(g, p, r); g.res[p][to]++;
    } else {
        g.res[p][a - A_DISCARD]--;
        if (--g.owe[p] == 0) {
            if (g.owe[1 - p]) g.cur = 1 - p;
            else { g.cur = g.turn_seat; g.phase = ROBBER; }
        }
    }
}

// --- Setup ---
static void shuffle(Rng& r, i8* x, int n) { for (int i = n - 1; i > 0; i--) std::swap(x[i], x[r.below(i + 1)]); }
static void reset(Game& g, uint64_t seed) {
    memset(&g, 0, sizeof g);
    g.rng.s = seed * 0x2545F4914F6CDD1Dull + 0x1234567;
    static const i8 types[19] = {0,0,0,0, 1,1,1, 2,2,2,2, 3,3,3,3, 4,4,4, -1};
    static const i8 nums[18] = {2,3,3,4,4,5,5,6,6,8,8,9,9,10,10,11,11,12};
    static const i8 ports[9] = {6,6,6,6,1,2,3,4,5};
    for (bool ok = false; !ok;) {
        i8 n[18];
        memcpy(g.tres, types, 19); shuffle(g.rng, g.tres, 19);
        memcpy(n, nums, 18); shuffle(g.rng, n, 18);
        for (int t = 0, k = 0; t < 19; t++) { g.tnum[t] = g.tres[t] < 0 ? 0 : n[k++]; if (g.tres[t] < 0) g.robber = (i8)t; }
        ok = true;
        for (int a = 0; a < 19; a++) for (int b = 0; b < a; b++)
            if (tile_adj[a][b] && (g.tnum[a] == 6 || g.tnum[a] == 8) && (g.tnum[b] == 6 || g.tnum[b] == 8)) ok = false;
    }
    i8 pt[9]; memcpy(pt, ports, 9); shuffle(g.rng, pt, 9);
    const auto& at = port_edge[g.rng.below(10)];   // the site slides one port ring around the coast
    for (int i = 0; i < 9; i++) g.port[at[i][0]] = g.port[at[i][1]] = pt[i];
    memset(g.owner, -1, 54); memset(g.road, -1, 72);
    for (int d = 0; d < 5; d++) g.deck[d] = (i8)DECK0[d];
    for (int p = 0; p < 2; p++) { g.settle_left[p] = 5; g.city_left[p] = 4; g.road_left[p] = 15; }
    g.lr = g.la = g.winner = g.streak_seat = -1;
    g.first = g.cur = g.turn_seat = (i8)g.rng.below(2);
    g.phase = SETUP_SETTLE; g.turn = 1;
}

// --- Features, always from the seat `me`. Both resource hands are open; the opponent's
// development cards appear only as a count, and unseen cards as a public pool.
static const int FN = 26, FE = 6, FT = 11, FP = 46, FG = 40;
static const float PIPS[13] = {0, 0, 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1};
static void encode(const Game& g, int me, float* N, float* E, float* T, float* P, float* G) {
    memset(N, 0, 54 * FN * 4); memset(E, 0, 72 * FE * 4); memset(T, 0, 19 * FT * 4);
    memset(P, 0, 2 * FP * 4); memset(G, 0, FG * 4);
    float make[2][5] = {{0}}, lost[2] = {0};
    for (int t = 0; t < 19; t++) {
        float* f = T + t * FT; int r = g.tres[t];
        if (r >= 0) f[r] = 1; else f[5] = 1;
        f[6] = PIPS[g.tnum[t]] / 5; f[7] = g.robber == t; f[8] = g.tnum[t] / 12.f;
        for (int k = 0; k < 6; k++) {
            int n = tile_node[t][k], o = g.owner[n];
            if (o >= 0) f[9 + (o != me)] += g.level[n] / 4.f;
            float* v = N + n * FN;
            if (r >= 0) {
                float x = PIPS[g.tnum[t]] / 5;
                v[4 + r] += x; v[9] += x;
                if (g.robber == t) v[10] += x;
                if (o >= 0) {
                    if (g.robber == t) lost[o != me] += x * g.level[n];
                    else make[o != me][r] += x * g.level[n];
                }
            }
        }
    }
    int dist[2][54];
    for (int s = 0; s < 2; s++) {      // roads still needed to reach each node, capped at 4
        int p = s ? 1 - me : me, *d = dist[s];
        for (int n = 0; n < 54; n++)
            d[n] = (g.owner[n] == p || (touches_road(g, p, n) && (g.owner[n] < 0))) ? 0 : 9;
        for (int round = 1; round <= 4; round++) {
            for (int e = 0; e < 72; e++) if (g.road[e] < 0) for (int z = 0; z < 2; z++) {
                int a = edge_node[e][z], b = edge_node[e][1 - z];
                if (d[a] == round - 1 && d[b] > round && (g.owner[a] < 0 || g.owner[a] == p)) d[b] = round;
            }
        }
    }
    for (int n = 0; n < 54; n++) {
        float* v = N + n * FN; int o = g.owner[n];
        if (o >= 0) v[(o == me ? 0 : 2) + g.level[n] - 1] = 1;
        if (g.port[n]) v[11 + g.port[n] - 1] = 1;                     // 11..16
        bool open = open_site(g, n);
        v[17] = open;
        for (int s = 0; s < 2; s++) {
            v[18 + s] = dist[s][n] < 9 ? 1.f - dist[s][n] / 5.f : 0;
            v[20 + s] = open && dist[s][n] == 0;
        }
        v[22] = open && dist[0][n] < dist[1][n]; v[23] = open && dist[1][n] < dist[0][n];
        v[24] = g.phase == SETUP_ROAD && g.setup_node == n;
        int kinds = 0; for (int r = 0; r < 5; r++) kinds += v[4 + r] > 0;
        v[25] = kinds / 3.f;
    }
    for (int e = 0; e < 72; e++) {
        float* f = E + e * FE;
        if (g.road[e] >= 0) f[g.road[e] != me] = 1;
        f[2] = road_ok(g, me, e); f[3] = road_ok(g, 1 - me, e);
        int open = open_site(g, edge_node[e][0]) + open_site(g, edge_node[e][1]);   // same from either end
        f[4] = open / 2.f; f[5] = open > 0;
    }
    for (int s = 0; s < 2; s++) {
        int p = s ? 1 - me : me; float* f = P + s * FP; int hand = hand_size(g, p), k = 0;
        for (int r = 0; r < 5; r++) f[k++] = g.res[p][r] / 5.f;                 // 0
        for (int r = 0; r < 5; r++) f[k++] = make[s][r] / 2.f;                  // 5
        for (int r = 0; r < 5; r++) f[k++] = rate(g, p, r) / 4.f;               // 10
        for (int c = 0; c < 4; c++) {                                          // 15: cards short of each purchase
            int miss = 0; for (int r = 0; r < 5; r++) miss += std::max(0, COST[c][r] - g.res[p][r]);
            f[k++] = miss / 5.f; f[k++] = miss == 0;
        }
        f[k++] = hand / 10.f; f[k++] = hand > 9; f[k++] = std::max(0, hand - 9) / 5.f;   // 23
        f[k++] = lost[s] / 2.f;
        f[k++] = public_vp(g, p) / 15.f; f[k++] = guarded(g, p);
        f[k++] = g.settle_left[p] / 5.f; f[k++] = g.city_left[p] / 4.f; f[k++] = g.road_left[p] / 15.f;
        f[k++] = g.road_len[p] / 10.f; f[k++] = g.lr == p; f[k++] = g.la == p;
        for (int d = 0; d < 5; d++) f[k++] = g.played[p][d] / 3.f;              // 35
        int held = 0, fresh = 0;
        for (int d = 0; d < 5; d++) { held += g.held[p][d]; fresh += g.fresh[p][d]; }
        f[k++] = held / 5.f; f[k++] = fresh / 3.f;
        f[k++] = g.sevens[p] / 5.f; f[k++] = p == g.turn_seat; f[k++] = p == g.first;
        f[k++] = g.owe[p] / 6.f;
    }
    int k = 0;
    for (int d = 0; d < 5; d++) G[k++] = g.held[me][d] / 2.f;                   // 0
    for (int d = 0; d < 5; d++) G[k++] = g.fresh[me][d];                        // 5
    for (int d = 0; d < 5; d++)                                               // 10: cards nobody has shown me
        G[k++] = (g.deck[d] + g.held[1 - me][d] + g.fresh[1 - me][d]) / (float)DECK0[d];
    int cards = 0; for (int d = 0; d < 5; d++) cards += g.deck[d];
    G[k++] = cards / 25.f;
    for (int r = 0; r < 5; r++) G[k++] = bank(g, r) / 19.f;                     // 16
    G[k++] = total_vp(g, me) / 15.f;
    if (g.phase < OVER) G[k + g.phase] = 1; k += 7;                           // 22
    G[k++] = g.cur == me; G[k++] = g.dev_used; G[k++] = g.rolled; G[k++] = g.free_roads / 2.f;
    G[k++] = std::min((int)g.turn, 200) / 100.f; G[k++] = g.step / 8.f;
    double w[11]; roll_weights(g, g.phase == PRE_ROLL ? g.cur : 1 - g.turn_seat, w);
    G[k++] = (float)w[5] * 3; G[k++] = (float)(w[4] + w[6]) * 2; G[k++] = (float)(w[3] + w[7]) * 2;
    G[k++] = (float)(w[2] + w[8]) * 2; G[k++] = (float)(w[0] + w[1] + w[9] + w[10]) * 2;
}

template <class F> static void parallel(int n, int threads, F f) {
    if (threads <= 1 || n < 64) { for (int i = 0; i < n; i++) f(i); return; }
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++) pool.emplace_back([=] { for (int i = n * t / threads; i < n * (t + 1) / threads; i++) f(i); });
    for (auto& t : pool) t.join();
}

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
API int duel_version() { return 1; }
API int duel_size() { return sizeof(Game); }
API void duel_widths(int* w) { w[0] = FN; w[1] = FE; w[2] = FT; w[3] = FP; w[4] = FG; w[5] = NA; }
API void duel_topology(const int* tn, const int* en, const int* pe) {
    memcpy(tile_node, tn, sizeof tile_node); memcpy(edge_node, en, sizeof edge_node); memcpy(port_edge, pe, sizeof port_edge);
    memset(node_edge, -1, sizeof node_edge); memset(node_adj, -1, sizeof node_adj); memset(node_tile, -1, sizeof node_tile);
    int c[54] = {0}, d[54] = {0};
    for (int e = 0; e < 72; e++) for (int s = 0; s < 2; s++) {
        int n = edge_node[e][s]; node_adj[n][c[n]] = edge_node[e][1 - s]; node_edge[n][c[n]++] = e;
    }
    for (int t = 0; t < 19; t++) for (int k = 0; k < 6; k++) node_tile[tile_node[t][k]][d[tile_node[t][k]]++] = t;
    for (int a = 0; a < 19; a++) for (int b = 0; b < 19; b++) {
        int same = 0;
        for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) same += tile_node[a][i] == tile_node[b][j];
        tile_adj[a][b] = a != b && same == 2;
    }
    for (int i = 0, a = 0; a < 5; a++) for (int b = a; b < 5; b++) { pair_a[i] = a; pair_b[i++] = b; }
}
API void duel_reset(Game* g, const uint64_t* seeds, int n) { for (int i = 0; i < n; i++) reset(g[i], seeds[i]); }
API void duel_step(Game* g, const int* actions, const int* chance, int n, int threads) {
    parallel(n, threads, [=](int i) { if (actions[i] >= 0) apply(g[i], actions[i], chance ? chance[i] : -1); });
}
// Play forced moves (one legal move) until a real choice, the end, or the turn cap.
API void duel_advance(Game* g, int n, int cap, int threads) {
    parallel(n, threads, [=](int i) {
        u8 m[NA];
        while (g[i].phase != OVER && g[i].turn <= cap && legal(g[i], m) == 1) {
            int a = 0; while (!m[a]) a++;
            apply(g[i], a, -1);
        }
    });
}
// Every outcome of move `a` if it draws a roll, card or theft: values for `chance` and their odds.
static int outcomes(const Game& g, int a, int* value, double* odds) {
    int p = g.cur, n = 0;
    if (a == A_ROLL) {
        double w[11]; roll_weights(g, p, w);
        for (int i = 0; i < 11; i++) if (w[i] > 0) { value[n] = i + 2; odds[n++] = w[i]; }
    } else if (a == A_BUY || (a >= A_ROBBER && a < A_ROLL)) {
        bool there = a == A_BUY;
        if (!there) for (int k = 0; k < 6; k++) there |= g.owner[tile_node[a - A_ROBBER][k]] == 1 - p;
        const i8* pile = a == A_BUY ? g.deck : g.res[1 - p];
        int cards = 0;
        for (int i = 0; i < 5; i++) cards += pile[i];
        if (there) for (int i = 0; i < 5; i++) if (pile[i]) { value[n] = i; odds[n++] = pile[i] / (double)cards; }
    }
    return n;
}
// duel_step then duel_advance, also listing every way each roll, card or theft could have gone.
// The luck of game i is the sum of weight * value over its listed positions: what happened minus the average.
// Returns the number of positions, or -1 if they do not fit.
API int duel_follow(Game* g, const int* actions, int n, int cap, Game* out, int* owner, double* weight, int room) {
    int used = 0;
    for (int i = 0; i < n; i++) {
        u8 m[NA];
        for (int a = actions[i];; a = -1) {
            if (a < 0) {
                if (g[i].phase == OVER || g[i].turn > cap || legal(g[i], m) != 1) break;
                for (a = 0; !m[a];) a++;
            }
            int value[11]; double odds[11];
            int k = outcomes(g[i], a, value, odds), at = used;
            if (k > 1) {
                if (used + k > room) return -1;
                for (int j = 0; j < k; j++, used++) {
                    out[used] = g[i]; apply(out[used], a, value[j]); owner[used] = i; weight[used] = -odds[j];
                }
            }
            Game before = g[i];
            apply(g[i], a, -1);
            if (k > 1) {
                int got = -1, p = before.cur;
                if (a == A_ROLL) got = g[i].last_roll;
                else for (int d = 0; d < 5; d++)
                    if (a == A_BUY ? g[i].deck[d] < before.deck[d] : g[i].res[p][d] > before.res[p][d]) got = d;
                for (int j = 0; j < k; j++) if (value[j] == got) weight[at + j] += 1;
            }
        }
    }
    return used;
}
API void duel_legal(const Game* g, u8* mask, int n, int threads) { parallel(n, threads, [=](int i) { legal(g[i], mask + i * NA); }); }
API void duel_encode(const Game* g, const int* seat, float* N, float* E, float* T, float* P, float* G, int n, int threads) {
    parallel(n, threads, [=](int i) {
        encode(g[i], seat ? seat[i] : g[i].cur, N + i * 54 * FN, E + i * 72 * FE, T + i * 19 * FT, P + i * 2 * FP, G + i * FG);
    });
}
// cur, phase, winner, turn, public vp 0/1, total vp 0/1
API void duel_info(const Game* g, int* out, int n) {
    for (int i = 0; i < n; i++, out += 8) {
        out[0] = g[i].cur; out[1] = g[i].phase; out[2] = g[i].winner; out[3] = g[i].turn;
        out[4] = public_vp(g[i], 0); out[5] = public_vp(g[i], 1); out[6] = total_vp(g[i], 0); out[7] = total_vp(g[i], 1);
    }
}
API void duel_note_roll(Game* g, int seat, int total) { note_roll(*g, seat, total); }
// Recompute what follows from the pieces: road lengths.
API void duel_refresh(Game* g) { for (int p = 0; p < 2; p++) g->road_len[p] = (i8)longest(*g, p); }
API void duel_odds(const Game* g, int seat, double* w) { roll_weights(*g, seat, w); }
// Random legal play, for speed measurement and fuzzing. Returns the number of moves.
API long long duel_random(uint64_t seed, int games, int cap) {
    long long total = 0; u8 m[NA]; Rng r{seed};
    for (int i = 0; i < games; i++) {
        Game g; reset(g, seed + i);
        while (g.phase != OVER && g.moves < cap) {
            int n = legal(g, m);
            if (!n) return -1 - i;
            int k = r.below(n), a = 0;
            for (;; a++) if (m[a] && k-- == 0) break;
            apply(g, a, -1);
            for (int p = 0; p < 2; p++) for (int q = 0; q < 5; q++) if (g.res[p][q] < 0 || bank(g, q) < 0) return -1000000 - i;
        }
        total += g.moves;
    }
    return total;
}
