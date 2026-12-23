"""Quick probe of Jackdaw native mechanics for Focused Gyms (Joker Draft + Arcana/Spectral Deck-Fix)."""
import json, time
from jackdaw import _core
from jackdaw.core import Game
from jackdaw.engine.actions import SelectBlind, PlayHand, CashOut, NextRound, Reroll, OpenBooster

g = Game.new("b_red", 1, "GYMPROBE1")
g.debug_add("j_stuntman")
g.step(SelectBlind())
while g.phase.name == "SELECTING_HAND":
    g.step(PlayHand(list(range(min(5, len(g.hand))))))
if g.phase.name == "ROUND_EVAL":
    g.step(CashOut())
assert g.phase.name == "SHOP", f"phase={g.phase.name}"
# remove stuntman for clean shop
d_tmp = json.loads(g._g.snapshot())
d_tmp["areas"]["jokers"] = []
g = Game(_core.Game.from_snapshot(json.dumps(d_tmp)))

d = json.loads(g._g.snapshot())
print("SHOP game keys:", sorted(d["game"].keys()))
print("SHOP current_round keys:", sorted(d["current_round"].keys()))
print("SHOP shop_jokers[0]:", d["areas"]["shop_jokers"][0]["center"])
print("SHOP shop_booster:", [c["center"] for c in d["areas"]["shop_booster"]])
print("SHOP shop_booster[0] full:", d["areas"]["shop_booster"][0])

# Test 4-joker shop via game.shop_joker_max = 4 + joker_rate=100 + free_rerolls=15!
d4 = json.loads(json.dumps(d))
d4["game"]["dollars"] = 999
d4["game"]["shop_joker_max"] = 4
d4["game"]["joker_rate"] = 100.0
d4["game"]["tarot_rate"] = 0.0
d4["game"]["planet_rate"] = 0.0
d4["current_round"]["free_rerolls"] = 15
g4 = Game(_core.Game.from_snapshot(json.dumps(d4)))
print("Before reroll shop_jokers:", [c.key for c in g4.shop_jokers])
t0 = time.perf_counter()
seen = set()
for _ in range(15):
    g4.step(Reroll())
    for c in g4.shop_jokers:
        seen.add(c.key)
t1 = time.perf_counter()
print(f"After 15 free rerolls ({(t1-t0)*1000:.2f}ms): {len(seen)} unique jokers seen, last 4={[c.key for c in g4.shop_jokers]}, free_rerolls_left={json.loads(g4._g.snapshot())['current_round']['free_rerolls']}")

# Test injecting p_arcana_mega_1 & p_spectral_mega_1 into shop_booster and opening!
b_tmpl = json.loads(json.dumps(d["areas"]["shop_booster"][0]))
b_tmpl["center"] = "p_arcana_mega_1"
b_tmpl["costs"]["cost"] = 0
b_tmpl["ability"]["extra"] = 5
d_pack = json.loads(json.dumps(d))
d_pack["game"]["dollars"] = 999
d_pack["areas"]["shop_booster"] = [b_tmpl]
gp = Game(_core.Game.from_snapshot(json.dumps(d_pack)))
gp.step(OpenBooster(0))
print("Opened Mega Arcana! phase=", gp.phase.name, "hand=", len(gp.hand), "pack_cards=", [c.key for c in gp.pack_cards])

# Test Mega Spectral!
b_sp = json.loads(json.dumps(b_tmpl))
b_sp["center"] = "p_spectral_mega_1"
b_sp["ability"]["extra"] = 4
d_sp = json.loads(json.dumps(d))
d_sp["game"]["dollars"] = 999
d_sp["areas"]["shop_booster"] = [b_sp]
gsp = Game(_core.Game.from_snapshot(json.dumps(d_sp)))
gsp.step(OpenBooster(0))
print("Opened Mega Spectral! phase=", gsp.phase.name, "hand=", len(gsp.hand), "pack_cards=", [c.key for c in gsp.pack_cards])

# Speed benchmark: 50 consecutive snapshot pack reloads + opens
from jackdaw.engine.actions import SkipPack
t0 = time.perf_counter()
cur_g = gp
for i in range(50):
    cur_g.step(SkipPack())
    snap = json.loads(cur_g._g.snapshot())
    nb = json.loads(json.dumps(b_tmpl if i % 5 != 4 else b_sp))
    nb["sort_id"] = int(snap["sim"]["next_sort_id"])
    snap["sim"]["next_sort_id"] = nb["sort_id"] + 1
    snap["areas"]["shop_booster"] = [nb]
    cur_g = Game(_core.Game.from_snapshot(json.dumps(snap)))
    cur_g.step(OpenBooster(0))
t1 = time.perf_counter()
print(f"50 back-to-back Arcana/Spectral pack reloads+opens: {(t1-t0)*1000:.1f}ms ({(t1-t0)*20:.2f}ms/pack)")
