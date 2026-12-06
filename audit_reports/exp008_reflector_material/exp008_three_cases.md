# EXP-008 第一阶段：三个必选完整对照样例

## ALFWorld S120 Example 4 (`alfworld_S120`, `fork_id=s117:q6:f2:d2`, `depth=2`)

- **A 版字符 / 估算 Token**：`3025` chars / `~1209` tokens
- **B 版字符 / 估算 Token**：`10451` chars / `~4177` tokens（相对 A `3.45x`）
- **B 版去重统计**：原始双分支动作 `95` 步 → 共享前缀去重后 `93` 步 → 连续重复段合并后 `92` 行；原始观测 `95` 次 → 精确文本去重后 `42` 个唯一观测（观测字符 `8358` → `3318`，压缩 `60.3%`）。

### 1) 原始历史轨迹骨架（全部原始步数与动作、观测长度）
- Left (Branch A, no-card): `50` steps | Right (Branch B, with-card): `45` steps | Shared prefix: `2` steps
```text
LEFT (50 steps):
  L s01 [d=1 valid=True exp=[]]: <action>go to countertop 1</action> -> (len=117) You arrive at countertop 1. On the countertop 1, you see a dishsponge 1, a soapbar 3, a soapbar 1, and a tissuebox 4.
  L s02 [d=1 valid=True exp=[]]: <action>take tissuebox 4 from countertop 1</action> -> (len=50) You pick up the tissuebox 4 from the countertop 1.
  L s03 [d=2 valid=True exp=[]]: <action>go to bathtubbasin 1</action> -> (len=91) You arrive at bathtubbasin 1. On the bathtubbasin 1, you see a cloth 3, and a dishsponge 3.
  L s04 [d=2 valid=True exp=[]]: <action>go to countertop 1</action> -> (len=102) You arrive at countertop 1. On the countertop 1, you see a dishsponge 1, a soapbar 3, and a soapbar 1.
  L s05 [d=2 valid=True exp=[]]: <action>go to handtowelholder 1</action> -> (len=81) You arrive at handtowelholder 1. On the handtowelholder 1, you see a handtowel 1.
  L s06 [d=2 valid=True exp=[]]: <action>go to cart 1</action> -> (len=133) You arrive at cart 1. On the cart 1, you see a candle 3, a candle 2, a cloth 2, a dishsponge 2, a spraybottle 3, and a toiletpaper 1.
  L s07 [d=2 valid=False exp=[]]:  -> (len=16) Nothing happens.
  L s08 [d=2 valid=True exp=[]]: <action>go to towelholder 1</action> -> (len=69) You arrive at towelholder 1. On the towelholder 1, you see a towel 1.
  L s09 [d=2 valid=True exp=[]]: <action>go to drawer 1</action> -> (len=47) You arrive at drawer 1. The drawer 1 is closed.
  L s10 [d=2 valid=True exp=[]]: <action>go to countertop 1</action> -> (len=102) You arrive at countertop 1. On the countertop 1, you see a dishsponge 1, a soapbar 3, and a soapbar 1.
  L s11 [d=2 valid=True exp=[]]: <action>move tissuebox 4 to countertop 1</action> -> (len=45) You move the tissuebox 4 to the countertop 1.
  L s12 [d=2 valid=True exp=[]]: <action>go to toilet 1</action> -> (len=100) You arrive at toilet 1. On the toilet 1, you see a soapbottle 1, a tissuebox 3, and a toiletpaper 2.
  L s13 [d=2 valid=True exp=[]]: <action>take tissuebox 3 from toilet 1</action> -> (len=46) You pick up the tissuebox 3 from the toilet 1.
  L s14 [d=3 valid=True exp=[]]: <action>go to countertop 1</action> -> (len=117) You arrive at countertop 1. On the countertop 1, you see a dishsponge 1, a soapbar 3, a soapbar 1, and a tissuebox 4.
  L s15 [d=3 valid=True exp=[]]: <action>go to drawer 1</action> -> (len=47) You arrive at drawer 1. The drawer 1 is closed.
  L s16 [d=3 valid=True exp=[]]: <action>open drawer 1</action> -> (len=68) You open the drawer 1. The drawer 1 is open. In it, you see nothing.
  L s17 [d=3 valid=True exp=[]]: <action>go to countertop 1</action> -> (len=117) You arrive at countertop 1. On the countertop 1, you see a dishsponge 1, a soapbar 3, a soapbar 1, and a tissuebox 4.
  L s18 [d=3 valid=True exp=[]]: <action>move tissuebox 3 to countertop 1</action> -> (len=45) You move the tissuebox 3 to the countertop 1.
  L s19 [d=3 valid=False exp=[]]:  -> (len=16) Nothing happens.
  L s20 [d=3 valid=True exp=[]]: <action>take tissuebox 4 from countertop 1</action> -> (len=50) You pick up the tissuebox 4 from the countertop 1.
  L s21 [d=3 valid=True exp=[]]: <action>go to cart 1</action> -> (len=133) You arrive at cart 1. On the cart 1, you see a candle 3, a candle 2, a cloth 2, a dishsponge 2, a spraybottle 3, and a toiletpaper 1.
  L s22 [d=3 valid=True exp=[]]: <action>move tissuebox 4 to cart 1</action> -> (len=39) You move the tissuebox 4 to the cart 1.
  L s23 [d=4 valid=True exp=[]]: <action>go to countertop 1</action> -> (len=117) You arrive at countertop 1. On the countertop 1, you see a dishsponge 1, a soapbar 3, a soapbar 1, and a tissuebox 3.
  L s24 [d=4 valid=True exp=[]]: <action>go to cart 1</action> -> (len=148) You arrive at cart 1. On the cart 1, you see a candle 3, a candle 2, a cloth 2, a dishsponge 2, a spraybottle 3, a tissuebox 4, and a toilet...
  L s25 [d=4 valid=True exp=[]]: <action>take tissuebox 4 from cart 1</action> -> (len=44) You pick up the tissuebox 4 from the cart 1.
  L s26 [d=4 valid=True exp=[]]: <action>go to countertop 1</action> -> (len=117) You arrive at countertop 1. On the countertop 1, you see a dishsponge 1, a soapbar 3, a soapbar 1, and a tissuebox 3.
  L s27 [d=4 valid=True exp=[]]: <action>look</action> -> (len=61) You are facing the countertop 1. Next to it, you see nothing.
  L s28 [d=4 valid=True exp=[]]: <action>examine countertop 1</action> -> (len=89) On the countertop 1, you see a dishsponge 1, a soapbar 3, a soapbar 1, and a tissuebox 3.
  L s29 [d=4 valid=True exp=[]]: <action>move tissuebox 4 to countertop 1</action> -> (len=45) You move the tissuebox 4 to the countertop 1.
  L s30 [d=4 valid=True exp=[]]: <action>look</action> -> (len=61) You are facing the countertop 1. Next to it, you see nothing.
  L s31 [d=4 valid=True exp=[]]: <action>go to drawer 1</action> -> (len=69) You arrive at drawer 1. The drawer 1 is open. In it, you see nothing.
  L s32 [d=4 valid=False exp=[]]:  -> (len=16) Nothing happens.
  L s33 [d=4 valid=True exp=[]]: <action>go to cart 1</action> -> (len=133) You arrive at cart 1. On the cart 1, you see a candle 3, a candle 2, a cloth 2, a dishsponge 2, a spraybottle 3, and a toiletpaper 1.
  L s34 [d=4 valid=True exp=[]]: <action>examine cart 1</action> -> (len=111) On the cart 1, you see a candle 3, a candle 2, a cloth 2, a dishsponge 2, a spraybottle 3, and a toiletpaper 1.
  L s35 [d=4 valid=True exp=[]]: <action>take toiletpaper 1 from cart 1</action> -> (len=46) You pick up the toiletpaper 1 from the cart 1.
  L s36 [d=4 valid=True exp=[]]: <action>go to countertop 1</action> -> (len=132) You arrive at countertop 1. On the countertop 1, you see a dishsponge 1, a soapbar 3, a soapbar 1, a tissuebox 4, and a tissuebox 3.
  L s37 [d=4 valid=False exp=[]]:  -> (len=16) Nothing happens.
  L s38 [d=4 valid=True exp=[]]: <action>go to cart 1</action> -> (len=116) You arrive at cart 1. On the cart 1, you see a candle 3, a candle 2, a cloth 2, a dishsponge 2, and a spraybottle 3.
  L s39 [d=4 valid=True exp=[]]: <action>go to countertop 1</action> -> (len=132) You arrive at countertop 1. On the countertop 1, you see a dishsponge 1, a soapbar 3, a soapbar 1, a tissuebox 4, and a tissuebox 3.
  L s40 [d=4 valid=True exp=[]]: <action>go to drawer 2</action> -> (len=47) You arrive at drawer 2. The drawer 2 is closed.
  L s41 [d=4 valid=True exp=[]]: <action>open drawer 2</action> -> (len=72) You open the drawer 2. The drawer 2 is open. In it, you see a soapbar 2.
  L s42 [d=4 valid=True exp=[]]: <action>move toiletpaper 1 to drawer 1</action> -> (len=43) You move the toiletpaper 1 to the drawer 1.
  L s43 [d=4 valid=True exp=[]]: <action>go to drawer 3</action> -> (len=47) You arrive at drawer 3. The drawer 3 is closed.
  L s44 [d=4 valid=True exp=[]]: <action>go to countertop 1</action> -> (len=132) You arrive at countertop 1. On the countertop 1, you see a dishsponge 1, a soapbar 3, a soapbar 1, a tissuebox 4, and a tissuebox 3.
  L s45 [d=4 valid=True exp=[]]: <action>take tissuebox 3 from countertop 1</action> -> (len=50) You pick up the tissuebox 3 from the countertop 1.
  L s46 [d=4 valid=True exp=[]]: <action>go to drawer 3</action> -> (len=47) You arrive at drawer 3. The drawer 3 is closed.
  L s47 [d=4 valid=True exp=[]]: <action>go to countertop 1</action> -> (len=117) You arrive at countertop 1. On the countertop 1, you see a dishsponge 1, a soapbar 3, a soapbar 1, and a tissuebox 4.
  L s48 [d=4 valid=True exp=[]]: <action>go to drawer 1</action> -> (len=77) You arrive at drawer 1. The drawer 1 is open. In it, you see a toiletpaper 1.
  L s49 [d=4 valid=True exp=[]]: <action>go to countertop 1</action> -> (len=117) You arrive at countertop 1. On the countertop 1, you see a dishsponge 1, a soapbar 3, a soapbar 1, and a tissuebox 4.
  L s50 [d=4 valid=True exp=[]]: <action>go to cart 1</action> -> (len=116) You arrive at cart 1. On the cart 1, you see a candle 3, a candle 2, a cloth 2, a dishsponge 2, and a spraybottle 3.
RIGHT (45 steps):
  R s01 [d=1 valid=True exp=[]]: <action>go to countertop 1</action> -> (len=117) You arrive at countertop 1. On the countertop 1, you see a dishsponge 1, a soapbar 3, a soapbar 1, and a tissuebox 4.
  R s02 [d=1 valid=True exp=[]]: <action>take tissuebox 4 from countertop 1</action> -> (len=50) You pick up the tissuebox 4 from the countertop 1.
  R s03 [d=2 valid=True exp=['step_000032']]: <action>go to cart 1</action> -> (len=133) You arrive at cart 1. On the cart 1, you see a candle 3, a candle 2, a cloth 2, a dishsponge 2, a spraybottle 3, and a toiletpaper 1.
  R s04 [d=2 valid=True exp=['step_000032']]: <action>move tissuebox 4 to cart 1</action> -> (len=39) You move the tissuebox 4 to the cart 1.
  R s05 [d=3 valid=True exp=[]]: <action>go to countertop 1</action> -> (len=102) You arrive at countertop 1. On the countertop 1, you see a dishsponge 1, a soapbar 3, and a soapbar 1.
  R s06 [d=3 valid=True exp=[]]: <action>take dishsponge 1 from countertop 1</action> -> (len=51) You pick up the dishsponge 1 from the countertop 1.
  R s07 [d=3 valid=True exp=[]]: <action>go to cart 1</action> -> (len=148) You arrive at cart 1. On the cart 1, you see a candle 3, a candle 2, a cloth 2, a dishsponge 2, a spraybottle 3, a tissuebox 4, and a toilet...
  R s08 [d=3 valid=False exp=[]]:  -> (len=16) Nothing happens.
  R s09 [d=3 valid=True exp=[]]: <action>inventory</action> -> (len=33) You are carrying: a dishsponge 1.
  R s10 [d=3 valid=True exp=[]]: <action>go to drawer 2</action> -> (len=47) You arrive at drawer 2. The drawer 2 is closed.
  R s11 [d=3 valid=True exp=[]]: <action>open drawer 2</action> -> (len=72) You open the drawer 2. The drawer 2 is open. In it, you see a soapbar 2.
  R s12 [d=3 valid=True exp=[]]: <action>go to countertop 1</action> -> (len=86) You arrive at countertop 1. On the countertop 1, you see a soapbar 3, and a soapbar 1.
  R s13 [d=3 valid=True exp=[]]: <action>examine countertop 1</action> -> (len=58) On the countertop 1, you see a soapbar 3, and a soapbar 1.
  R s14 [d=3 valid=True exp=[]]: <action>examine countertop 1</action> -> (len=58) On the countertop 1, you see a soapbar 3, and a soapbar 1.
  R s15 [d=3 valid=True exp=[]]: <action>go to drawer 1</action> -> (len=47) You arrive at drawer 1. The drawer 1 is closed.
  R s16 [d=3 valid=True exp=[]]: <action>go to countertop 1</action> -> (len=86) You arrive at countertop 1. On the countertop 1, you see a soapbar 3, and a soapbar 1.
  R s17 [d=3 valid=True exp=[]]: <action>go to sinkbasin 1</action> -> (len=63) You arrive at sinkbasin 1. On the sinkbasin 1, you see nothing.
  R s18 [d=3 valid=True exp=[]]: <action>go to drawer 2</action> -> (len=73) You arrive at drawer 2. The drawer 2 is open. In it, you see a soapbar 2.
  R s19 [d=3 valid=True exp=[]]: <action>go to countertop 1</action> -> (len=86) You arrive at countertop 1. On the countertop 1, you see a soapbar 3, and a soapbar 1.
  R s20 [d=3 valid=True exp=[]]: <action>go to drawer 1</action> -> (len=47) You arrive at drawer 1. The drawer 1 is closed.
  R s21 [d=3 valid=True exp=[]]: <action>open drawer 1</action> -> (len=68) You open the drawer 1. The drawer 1 is open. In it, you see nothing.
  R s22 [d=3 valid=True exp=[]]: <action>go to countertop 1</action> -> (len=86) You arrive at countertop 1. On the countertop 1, you see a soapbar 3, and a soapbar 1.
  R s23 [d=3 valid=True exp=[]]: <action>examine countertop 1</action> -> (len=58) On the countertop 1, you see a soapbar 3, and a soapbar 1.
  R s24 [d=3 valid=True exp=[]]: <action>go to drawer 1</action> -> (len=69) You arrive at drawer 1. The drawer 1 is open. In it, you see nothing.
  R s25 [d=3 valid=True exp=[]]: <action>go to countertop 1</action> -> (len=86) You arrive at countertop 1. On the countertop 1, you see a soapbar 3, and a soapbar 1.
  R s26 [d=3 valid=True exp=[]]: <action>go to drawer 2</action> -> (len=73) You arrive at drawer 2. The drawer 2 is open. In it, you see a soapbar 2.
  R s27 [d=3 valid=True exp=[]]: <action>go to cart 1</action> -> (len=148) You arrive at cart 1. On the cart 1, you see a candle 3, a candle 2, a cloth 2, a dishsponge 2, a spraybottle 3, a tissuebox 4, and a toilet...
  R s28 [d=3 valid=True exp=[]]: <action>go to countertop 1</action> -> (len=86) You arrive at countertop 1. On the countertop 1, you see a soapbar 3, and a soapbar 1.
  R s29 [d=3 valid=False exp=[]]:  -> (len=16) Nothing happens.
  R s30 [d=3 valid=True exp=[]]: <action>go to toilet 1</action> -> (len=100) You arrive at toilet 1. On the toilet 1, you see a soapbottle 1, a tissuebox 3, and a toiletpaper 2.
  R s31 [d=3 valid=True exp=[]]: <action>go to countertop 1</action> -> (len=86) You arrive at countertop 1. On the countertop 1, you see a soapbar 3, and a soapbar 1.
  R s32 [d=3 valid=True exp=[]]: <action>go to toilet 1</action> -> (len=100) You arrive at toilet 1. On the toilet 1, you see a soapbottle 1, a tissuebox 3, and a toiletpaper 2.
  R s33 [d=3 valid=True exp=[]]: <action>go to cart 1</action> -> (len=148) You arrive at cart 1. On the cart 1, you see a candle 3, a candle 2, a cloth 2, a dishsponge 2, a spraybottle 3, a tissuebox 4, and a toilet...
  R s34 [d=3 valid=True exp=[]]: <action>go to countertop 1</action> -> (len=86) You arrive at countertop 1. On the countertop 1, you see a soapbar 3, and a soapbar 1.
  R s35 [d=3 valid=True exp=[]]: <action>go to toilet 1</action> -> (len=100) You arrive at toilet 1. On the toilet 1, you see a soapbottle 1, a tissuebox 3, and a toiletpaper 2.
  R s36 [d=3 valid=True exp=[]]: <action>go to countertop 1</action> -> (len=86) You arrive at countertop 1. On the countertop 1, you see a soapbar 3, and a soapbar 1.
  R s37 [d=3 valid=True exp=[]]: <action>go to cart 1</action> -> (len=148) You arrive at cart 1. On the cart 1, you see a candle 3, a candle 2, a cloth 2, a dishsponge 2, a spraybottle 3, a tissuebox 4, and a toilet...
  R s38 [d=3 valid=True exp=[]]: <action>go to toilet 1</action> -> (len=100) You arrive at toilet 1. On the toilet 1, you see a soapbottle 1, a tissuebox 3, and a toiletpaper 2.
  R s39 [d=3 valid=True exp=[]]: <action>move dishsponge 1 to toilet 1</action> -> (len=42) You move the dishsponge 1 to the toilet 1.
  R s40 [d=3 valid=True exp=[]]: <action>take tissuebox 3 from toilet 1</action> -> (len=46) You pick up the tissuebox 3 from the toilet 1.
  R s41 [d=4 valid=True exp=[]]: <action>go to cart 1</action> -> (len=148) You arrive at cart 1. On the cart 1, you see a candle 3, a candle 2, a cloth 2, a dishsponge 2, a spraybottle 3, a tissuebox 4, and a toilet...
  R s42 [d=4 valid=True exp=[]]: <action>go to toilet 1</action> -> (len=101) You arrive at toilet 1. On the toilet 1, you see a dishsponge 1, a soapbottle 1, and a toiletpaper 2.
  R s43 [d=4 valid=True exp=[]]: <action>go to toiletpaperhanger 1</action> -> (len=79) You arrive at toiletpaperhanger 1. On the toiletpaperhanger 1, you see nothing.
  R s44 [d=4 valid=True exp=[]]: <action>go to cart 1</action> -> (len=148) You arrive at cart 1. On the cart 1, you see a candle 3, a candle 2, a cloth 2, a dishsponge 2, a spraybottle 3, a tissuebox 4, and a toilet...
  R s45 [d=4 valid=True exp=[]]: <action>move tissuebox 3 to cart 1</action> -> (len=39) You move the tissuebox 3 to the cart 1.
```

### 2) A 版实际展示素材（现役 V0 格式化）
```text
### Example 4 [internal=2, phase_scope=pick]
Task: find two tissuebox and put them in cart. (task_type=pick_two_obj_and_place)
Last 2 steps before fork:
  Step 1: go to countertop 1 -> You arrive at countertop 1. On the countertop 1, you see a dishsponge 1, a soapbar 3, a soapbar 1, and a tissuebox 4.
  Step 2: take tissuebox 4 from countertop 1 -> You pick up the tissuebox 4 from the countertop 1.
Fork observation: You pick up the tissuebox 4 from the countertop 1.
Added card to Branch B: step_000032: A matching object is held during a two-object placement task and has not yet been delivered. -> Carry the held object to the requested destination and move it there immediately upon arrival, opening the destination if needed.
Branch A (no-card) current-phase trajectory (11 steps):
  Step 1: go to bathtubbasin 1 -> You arrive at bathtubbasin 1. On the bathtubbasin 1, you see a cloth 3, and a dishsponge 3.
  Step 2: go to countertop 1 -> You arrive at countertop 1. On the countertop 1, you see a dishsponge 1, a soapbar 3, and a soapbar 1.
  Step 3: go to handtowelholder 1 -> You arrive at handtowelholder 1. On the handtowelholder 1, you see a handtowel 1.
  Step 4: go to cart 1 -> You arrive at cart 1. On the cart 1, you see a candle 3, a candle 2, a cloth 2, a dishsponge 2, a spraybottle 3, and a toiletpaper 1.
  Step 5: [INVALID_FORMAT; env_executed=go to drawer 3 cabinets] -> Nothing happens.
  Step 6: go to towelholder 1 -> You arrive at towelholder 1. On the towelholder 1, you see a towel 1.
  Step 7: go to drawer 1 -> You arrive at drawer 1. The drawer 1 is closed.
  Step 8: go to countertop 1 -> You arrive at countertop 1. On the countertop 1, you see a dishsponge 1, a soapbar 3, and a soapbar 1.
  Step 9: move tissuebox 4 to countertop 1 -> You move the tissuebox 4 to the countertop 1.
  Step 10: go to toilet 1 -> You arrive at toilet 1. On the toilet 1, you see a soapbottle 1, a tissuebox 3, and a toiletpaper 2.
  Step 11: take tissuebox 3 from toilet 1 -> You pick up the tissuebox 3 from the toilet 1.
Branch B (with-card/alt) current-phase trajectory (2 steps):
  Step 1: go to cart 1 -> You arrive at cart 1. On the cart 1, you see a candle 3, a candle 2, a cloth 2, a dishsponge 2, a spraybottle 3, and a toiletpaper 1.
  Step 2: move tissuebox 4 to cart 1 -> You move the tissuebox 4 to the cart 1.
Current-phase outcome:
  Branch A (no-card): REACHED next milestone in 11 steps (receipt: "You pick up the tissuebox 3 from the toilet 1.")
  Branch B (with-card/alt): REACHED next milestone in 2 steps (receipt: "You move the tissuebox 4 to the cart 1.")
Downstream & final subtree outcome:
  Branch A (no-card): +37 downstream steps (to depth 4) -> rep failed (last: "You arrive at cart 1. On the cart 1, you see a candle 3, a candle 2, a cloth 2, a dishsponge 2, and a spraybottle 3."); final subtree wins=0/3, val=0.00
  Branch B (with-card/alt): +41 downstream steps (to depth 4) -> rep solved (last: "You move the tissuebox 3 to the cart 1."); final subtree wins=2/3, val=0.50
```

### 3) B 版完整展示素材（完整行为骨架 + 结构性观测去重）
```text
### Example 4 [internal=2, phase_scope=pick]
Task: find two tissuebox and put them in cart.
Task/Page scope tag: pick_two_obj_and_place | Fork ID: s117:q6:f2:d2 | Fork depth: 2
Outcomes: Branch A (no-card/left: subtree_val=0.0, success_leaves=0/3, rep_reward=0.0 (rep=losing_leaf)) vs Branch B (with-card/right: subtree_val=0.5, success_leaves=2/3, rep_reward=1.0 (rep=winning_leaf)) | delta=0.5 | winner=right | source=positive_rescue
Fork added experience on Branch B: [step_000032] A matching object is held during a two-object placement task and has not yet been delivered. -> Carry the held object to the requested destination and move it there immediately upon arrival, opening the destination if needed.
  Initial observation: [O1] -= Welcome to TextWorld, ALFRED! =-

You are in the middle of a room. Looking quickly around you, you see a bathtubbasin 1, a cart 1, a countertop 1, a drawer 4, a drawer 3, a drawer 2, a drawer 1, a garbagecan 1, a handtowelholder 1, a shelf 1, a sinkbasin 1, a toilet 1, a toiletpaperhanger 1, and a towelholder 1.

Your task is to: find two tissuebox and put them in cart.
  Shared prefix (2 steps before fork, shown once):
    s1: <action>go to countertop 1</action> -> [O2] You arrive at countertop 1. On the countertop 1, you see a dishsponge 1, a soapbar 3, a soapbar 1, and a tissuebox 4.
    s2: <action>take tissuebox 4 from countertop 1</action> -> [O3] You pick up the tissuebox 4 from the countertop 1.
  Fork state observation (depth=2): [same displayed text as O3]
  Branch A (no-card/left, 48 post-fork steps):
    s3: <action>go to bathtubbasin 1</action> -> [O4] You arrive at bathtubbasin 1. On the bathtubbasin 1, you see a cloth 3, and a dishsponge 3.
    s4: <action>go to countertop 1</action> -> [O5] You arrive at countertop 1. On the countertop 1, you see a dishsponge 1, a soapbar 3, and a soapbar 1.
    s5: <action>go to handtowelholder 1</action> -> [O6] You arrive at handtowelholder 1. On the handtowelholder 1, you see a handtowel 1.
    s6: <action>go to cart 1</action> -> [O7] You arrive at cart 1. On the cart 1, you see a candle 3, a candle 2, a cloth 2, a dishsponge 2, a spraybottle 3, and a toiletpaper 1.
    s7: [INVALID] go to drawer 3 cabinets -> [O8] Nothing happens.
    s8: <action>go to towelholder 1</action> -> [O9] You arrive at towelholder 1. On the towelholder 1, you see a towel 1.
    s9: <action>go to drawer 1</action> -> [O10] You arrive at drawer 1. The drawer 1 is closed.
    s10: <action>go to countertop 1</action> -> [same displayed text as O5]
    s11: <action>move tissuebox 4 to countertop 1</action> -> [O11] You move the tissuebox 4 to the countertop 1.
    s12: <action>go to toilet 1</action> -> [O12] You arrive at toilet 1. On the toilet 1, you see a soapbottle 1, a tissuebox 3, and a toiletpaper 2.
    s13: <action>take tissuebox 3 from toilet 1</action> -> [O13] You pick up the tissuebox 3 from the toilet 1.
    s14: <action>go to countertop 1</action> -> [same displayed text as O2]
    s15: <action>go to drawer 1</action> -> [same displayed text as O10]
    s16: <action>open drawer 1</action> -> [O14] You open the drawer 1. The drawer 1 is open. In it, you see nothing.
    s17: <action>go to countertop 1</action> -> [same displayed text as O2]
    s18: <action>move tissuebox 3 to countertop 1</action> -> [O15] You move the tissuebox 3 to the countertop 1.
    s19: [INVALID] go to catalogfolder 1 -> [same displayed text as O8]
    s20: <action>take tissuebox 4 from countertop 1</action> -> [same displayed text as O3]
    s21: <action>go to cart 1</action> -> [same displayed text as O7]
    s22: <action>move tissuebox 4 to cart 1</action> -> [O16] You move the tissuebox 4 to the cart 1.
    s23: <action>go to countertop 1</action> -> [O17] You arrive at countertop 1. On the countertop 1, you see a dishsponge 1, a soapbar 3, a soapbar 1, and a tissuebox 3.
    s24: <action>go to cart 1</action> -> [O18] You arrive at cart 1. On the cart 1, you see a candle 3, a candle 2, a cloth 2, a dishsponge 2, a spraybottle 3, a tissuebox 4, and a toiletpaper 1.
    s25: <action>take tissuebox 4 from cart 1</action> -> [O19] You pick up the tissuebox 4 from the cart 1.
    s26: <action>go to countertop 1</action> -> [same displayed text as O17]
    s27: <action>look</action> -> [O20] You are facing the countertop 1. Next to it, you see nothing.
    s28: <action>examine countertop 1</action> -> [O21] On the countertop 1, you see a dishsponge 1, a soapbar 3, a soapbar 1, and a tissuebox 3.
    s29: <action>move tissuebox 4 to countertop 1</action> -> [same displayed text as O11]
    s30: <action>look</action> -> [same displayed text as O20]
    s31: <action>go to drawer 1</action> -> [O22] You arrive at drawer 1. The drawer 1 is open. In it, you see nothing.
    s32: [INVALID] go to drawer 2 -> [same displayed text as O8]
    s33: <action>go to cart 1</action> -> [same displayed text as O7]
    s34: <action>examine cart 1</action> -> [O23] On the cart 1, you see a candle 3, a candle 2, a cloth 2, a dishsponge 2, a spraybottle 3, and a toiletpaper 1.
    s35: <action>take toiletpaper 1 from cart 1</action> -> [O24] You pick up the toiletpaper 1 from the cart 1.
    s36: <action>go to countertop 1</action> -> [O25] You arrive at countertop 1. On the countertop 1, you see a dishsponge 1, a soapbar 3, a soapbar 1, a tissuebox 4, and a tissuebox 3.
    s37: [INVALID] go to totable 4 -> [same displayed text as O8]
    s38: <action>go to cart 1</action> -> [O26] You arrive at cart 1. On the cart 1, you see a candle 3, a candle 2, a cloth 2, a dishsponge 2, and a spraybottle 3.
    s39: <action>go to countertop 1</action> -> [same displayed text as O25]
    s40: <action>go to drawer 2</action> -> [O27] You arrive at drawer 2. The drawer 2 is closed.
    s41: <action>open drawer 2</action> -> [O28] You open the drawer 2. The drawer 2 is open. In it, you see a soapbar 2.
    s42: <action>move toiletpaper 1 to drawer 1</action> -> [O29] You move the toiletpaper 1 to the drawer 1.
    s43: <action>go to drawer 3</action> -> [O30] You arrive at drawer 3. The drawer 3 is closed.
    s44: <action>go to countertop 1</action> -> [same displayed text as O25]
    s45: <action>take tissuebox 3 from countertop 1</action> -> [O31] You pick up the tissuebox 3 from the countertop 1.
    s46: <action>go to drawer 3</action> -> [same displayed text as O30]
    s47: <action>go to countertop 1</action> -> [same displayed text as O2]
    s48: <action>go to drawer 1</action> -> [O32] You arrive at drawer 1. The drawer 1 is open. In it, you see a toiletpaper 1.
    s49: <action>go to countertop 1</action> -> [same displayed text as O2]
    s50: <action>go to cart 1</action> -> [same displayed text as O26]
  Branch B (with-card/right, 43 post-fork steps):
    @step 3 injected_exp: step_000032 (shown above)
    s3: <action>go to cart 1</action> -> [same displayed text as O7]
    s4: <action>move tissuebox 4 to cart 1</action> -> [same displayed text as O16]
    s5: <action>go to countertop 1</action> -> [same displayed text as O5]
    s6: <action>take dishsponge 1 from countertop 1</action> -> [O33] You pick up the dishsponge 1 from the countertop 1.
    s7: <action>go to cart 1</action> -> [same displayed text as O18]
    s8: [INVALID] examine countertop 1 -> [same displayed text as O8]
    s9: <action>inventory</action> -> [O34] You are carrying: a dishsponge 1.
    s10: <action>go to drawer 2</action> -> [same displayed text as O27]
    s11: <action>open drawer 2</action> -> [same displayed text as O28]
    s12: <action>go to countertop 1</action> -> [O35] You arrive at countertop 1. On the countertop 1, you see a soapbar 3, and a soapbar 1.
    s13-s14 (x2): <action>examine countertop 1</action> -> [O36] On the countertop 1, you see a soapbar 3, and a soapbar 1.
    s15: <action>go to drawer 1</action> -> [same displayed text as O10]
    s16: <action>go to countertop 1</action> -> [same displayed text as O35]
    s17: <action>go to sinkbasin 1</action> -> [O37] You arrive at sinkbasin 1. On the sinkbasin 1, you see nothing.
    s18: <action>go to drawer 2</action> -> [O38] You arrive at drawer 2. The drawer 2 is open. In it, you see a soapbar 2.
    s19: <action>go to countertop 1</action> -> [same displayed text as O35]
    s20: <action>go to drawer 1</action> -> [same displayed text as O10]
    s21: <action>open drawer 1</action> -> [same displayed text as O14]
    s22: <action>go to countertop 1</action> -> [same displayed text as O35]
    s23: <action>examine countertop 1</action> -> [same displayed text as O36]
    s24: <action>go to drawer 1</action> -> [same displayed text as O22]
    s25: <action>go to countertop 1</action> -> [same displayed text as O35]
    s26: <action>go to drawer 2</action> -> [same displayed text as O38]
    s27: <action>go to cart 1</action> -> [same displayed text as O18]
    s28: <action>go to countertop 1</action> -> [same displayed text as O35]
    s29: [INVALID] move soapbar 1 to countertop 1 -> [same displayed text as O8]
    s30: <action>go to toilet 1</action> -> [same displayed text as O12]
    s31: <action>go to countertop 1</action> -> [same displayed text as O35]
    s32: <action>go to toilet 1</action> -> [same displayed text as O12]
    s33: <action>go to cart 1</action> -> [same displayed text as O18]
    s34: <action>go to countertop 1</action> -> [same displayed text as O35]
    s35: <action>go to toilet 1</action> -> [same displayed text as O12]
    s36: <action>go to countertop 1</action> -> [same displayed text as O35]
    s37: <action>go to cart 1</action> -> [same displayed text as O18]
    s38: <action>go to toilet 1</action> -> [same displayed text as O12]
    s39: <action>move dishsponge 1 to toilet 1</action> -> [O39] You move the dishsponge 1 to the toilet 1.
    s40: <action>take tissuebox 3 from toilet 1</action> -> [same displayed text as O13]
    s41: <action>go to cart 1</action> -> [same displayed text as O18]
    s42: <action>go to toilet 1</action> -> [O40] You arrive at toilet 1. On the toilet 1, you see a dishsponge 1, a soapbottle 1, and a toiletpaper 2.
    s43: <action>go to toiletpaperhanger 1</action> -> [O41] You arrive at toiletpaperhanger 1. On the toiletpaperhanger 1, you see nothing.
    s44: <action>go to cart 1</action> -> [same displayed text as O18]
    s45: <action>move tissuebox 3 to cart 1</action> -> [O42] You move the tissuebox 3 to the cart 1.
```

## WebShop S50 Candidate #5 (`webshop_S50`, `fork_id=s49:q0:f5:d3`, `depth=3`)

- **A 版字符 / 估算 Token**：`2418` chars / `~1020` tokens
- **B 版字符 / 估算 Token**：`5533` chars / `~2334` tokens（相对 A `2.29x`）
- **B 版去重统计**：原始双分支动作 `19` 步 → 共享前缀去重后 `17` 步 → 连续重复段合并后 `15` 行；原始观测 `18` 次 → 精确文本去重后 `4` 个唯一观测（观测字符 `12587` → `2920`，压缩 `76.8%`）。

### 1) 原始历史轨迹骨架（全部原始步数与动作、观测长度）
- Left (Branch A, no-card): `13` steps | Right (Branch B, with-card): `6` steps | Shared prefix: `2` steps
```text
LEFT (13 steps):
  L s01 [d=1 valid=True exp=[]]: <action>search[men's dress shirts, polyester heather, heather cotton, cotton heather, needle sleeve, classic fit, purple, women, size 4t, price less than 50]</action> -> (len=1169) 'Back to Search' [SEP] 'Page 1 (Total results: 50)' [SEP] 'Next >' [SEP] 'B09P39QN2W' [SEP] 'I Tackled 100 Day Of School Football Boy 100th ...
  L s02 [d=2 valid=True exp=[]]: <action>click[b09p39qn2w]</action> -> (len=607) 'Back to Search' [SEP] '< Prev' [SEP] 'fit type' [SEP] 'men' [SEP] 'women' [SEP] 'youth' [SEP] 'color' [SEP] 'black' [SEP] 'navy' [SEP] 'asp...
  L s03 [d=3 valid=True exp=[]]: <action>click[women]</action> -> (len=607) 'Back to Search' [SEP] '< Prev' [SEP] 'fit type' [SEP] 'men' [SEP] 'women' [SEP] 'youth' [SEP] 'color' [SEP] 'black' [SEP] 'navy' [SEP] 'asp...
  L s04 [d=3 valid=True exp=[]]: <action>click[4t]</action> -> (len=607) 'Back to Search' [SEP] '< Prev' [SEP] 'fit type' [SEP] 'men' [SEP] 'women' [SEP] 'youth' [SEP] 'color' [SEP] 'black' [SEP] 'navy' [SEP] 'asp...
  L s05 [d=3 valid=True exp=[]]: <action>click[purple]</action> -> (len=607) 'Back to Search' [SEP] '< Prev' [SEP] 'fit type' [SEP] 'men' [SEP] 'women' [SEP] 'youth' [SEP] 'color' [SEP] 'black' [SEP] 'navy' [SEP] 'asp...
  L s06 [d=3 valid=True exp=[]]: <action>click[classic fit]</action> -> (len=607) 'Back to Search' [SEP] '< Prev' [SEP] 'fit type' [SEP] 'men' [SEP] 'women' [SEP] 'youth' [SEP] 'color' [SEP] 'black' [SEP] 'navy' [SEP] 'asp...
  L s07 [d=3 valid=True exp=[]]: <action>click[purple]</action> -> (len=607) 'Back to Search' [SEP] '< Prev' [SEP] 'fit type' [SEP] 'men' [SEP] 'women' [SEP] 'youth' [SEP] 'color' [SEP] 'black' [SEP] 'navy' [SEP] 'asp...
  L s08 [d=3 valid=True exp=[]]: <action>click[4t]</action> -> (len=607) 'Back to Search' [SEP] '< Prev' [SEP] 'fit type' [SEP] 'men' [SEP] 'women' [SEP] 'youth' [SEP] 'color' [SEP] 'black' [SEP] 'navy' [SEP] 'asp...
  L s09 [d=3 valid=True exp=[]]: <action>click[purple]</action> -> (len=607) 'Back to Search' [SEP] '< Prev' [SEP] 'fit type' [SEP] 'men' [SEP] 'women' [SEP] 'youth' [SEP] 'color' [SEP] 'black' [SEP] 'navy' [SEP] 'asp...
  L s10 [d=3 valid=True exp=[]]: <action>click[purple]</action> -> (len=607) 'Back to Search' [SEP] '< Prev' [SEP] 'fit type' [SEP] 'men' [SEP] 'women' [SEP] 'youth' [SEP] 'color' [SEP] 'black' [SEP] 'navy' [SEP] 'asp...
  L s11 [d=3 valid=True exp=[]]: <action>click[purple]</action> -> (len=607) 'Back to Search' [SEP] '< Prev' [SEP] 'fit type' [SEP] 'men' [SEP] 'women' [SEP] 'youth' [SEP] 'color' [SEP] 'black' [SEP] 'navy' [SEP] 'asp...
  L s12 [d=3 valid=False exp=[]]:  -> (len=607) 'Back to Search' [SEP] '< Prev' [SEP] 'fit type' [SEP] 'men' [SEP] 'women' [SEP] 'youth' [SEP] 'color' [SEP] 'black' [SEP] 'navy' [SEP] 'asp...
  L s13 [d=3 valid=True exp=[]]: <action>click[buy now]</action> -> (len=579) Thank you for shopping with us! [SEP] Your code: [SEP] None [SEP] (Paste it in your MTurk interface.) [SEP] Purchased [SEP] asin [SEP] B09P3...
RIGHT (6 steps):
  R s01 [d=1 valid=True exp=[]]: <action>search[men's dress shirts, polyester heather, heather cotton, cotton heather, needle sleeve, classic fit, purple, women, size 4t, price less than 50]</action> -> (len=1169) 'Back to Search' [SEP] 'Page 1 (Total results: 50)' [SEP] 'Next >' [SEP] 'B09P39QN2W' [SEP] 'I Tackled 100 Day Of School Football Boy 100th ...
  R s02 [d=2 valid=True exp=[]]: <action>click[b09p39qn2w]</action> -> (len=607) 'Back to Search' [SEP] '< Prev' [SEP] 'fit type' [SEP] 'men' [SEP] 'women' [SEP] 'youth' [SEP] 'color' [SEP] 'black' [SEP] 'navy' [SEP] 'asp...
  R s03 [d=3 valid=True exp=['step_000006']]: <action>click[women]</action> -> (len=607) 'Back to Search' [SEP] '< Prev' [SEP] 'fit type' [SEP] 'men' [SEP] 'women' [SEP] 'youth' [SEP] 'color' [SEP] 'black' [SEP] 'navy' [SEP] 'asp...
  R s04 [d=3 valid=True exp=['step_000006']]: <action>click[b09p39qn2w]</action> -> (len=607) 'Back to Search' [SEP] '< Prev' [SEP] 'fit type' [SEP] 'men' [SEP] 'women' [SEP] 'youth' [SEP] 'color' [SEP] 'black' [SEP] 'navy' [SEP] 'asp...
  R s05 [d=3 valid=True exp=['step_000006']]: <action>click[purple]</action> -> (len=607) 'Back to Search' [SEP] '< Prev' [SEP] 'fit type' [SEP] 'men' [SEP] 'women' [SEP] 'youth' [SEP] 'color' [SEP] 'black' [SEP] 'navy' [SEP] 'asp...
  R s06 [d=3 valid=True exp=['step_000006']]: <action>click[buy now]</action> -> (len=565) Thank you for shopping with us! [SEP] Your code: [SEP] None [SEP] (Paste it in your MTurk interface.) [SEP] Purchased [SEP] asin [SEP] B09P3...
```

### 2) A 版实际展示素材（现役 V0 格式化）
```text
### Candidate #5 [Stage D3 | page_scope=item_page]
Goal: Find me machine wash men's dress shirts with polyester heathers, heathers cotton, cotton heather, needle sleeve, classic fit with color: purple, and fit type: women, and size: 4t, and price lower than 50.00 dollars
Pre-fork actions: s1: search[men's dress shirts, polyester heather, heather cotton, cotton heather, needle sleeve, classic fit, purple, women, size 4t, price less than 50] -> s2: click[b09p39qn2w]
Fork page (item_page): 'Back to Search' [SEP] '< Prev' [SEP] 'fit type' [SEP] 'men' [SEP] 'women' [SEP] 'youth' [SEP] 'color' [SEP] 'black' [SEP] 'navy' [SEP] 'asphalt' [SEP] 'cranberry' [SEP] 'kelly green' [SEP] 'brown' [SEP] 'olive' [SEP] 'dark heather' [SEP] 'purple' [SEP] 'royal blue' [SEP] 'size' [SEP] 'small' [SEP] 'medium' [SEP] 'large' [SEP] 'x-large' [SEP] 'xx-large' [SEP] '3x-large' [SEP] '2t' [SEP] '3t' [SEP] '4t' [SEP] 'x-small' [SEP] 'I Tackled 100 Day Of School Football Boy 100th Day School T-Shirt' [SEP] 'Price: $16.99' [SEP] 'Rating: N.A.' [SEP] 'Description' [SEP] 'Features' [SEP] 'Reviews' [SEP] 'Buy Now'
Outcomes: Branch A (exact_wins=1/1, subtree=1.00) vs Branch B (exact_wins=0/1, subtree=0.00) | higher=Branch A (-1.00) | added_exp_on_B=[step_000006] A suitable item shows the exact requested option labels, but clicking them leaves the page text unchanged. -> Select the exact requested label in each required group, then use Buy Now once the requirements are satisfied.
Branch A current-page actions:
  s3: click[women] -> (same item page)
  s4: click[4t] -> (same item page)
  s5: click[purple] -> (same item page)
  s6: click[classic fit] -> (same item page)
  s7: click[purple] -> (same item page)
  s8: click[4t] -> (same item page)
  s9-s11: click[purple] (x3) -> (same item page)
  s12: [invalid: <think> To find machine wash men's dress shirts with polyest] -> (same item page)
  s13: click[buy now] -> Purchased: ASIN=B09P39QN2W (I Tackled 100 Day Of School Football Boy 100th Day School T-Shirt) | options={"color": "purple", "fit type": "women", "size": "4t"} | score=1.0
Branch B current-page actions:
  s3: click[women] -> (same item page)
  s4: click[b09p39qn2w] -> (same item page)
  s5: click[purple] -> (same item page)
  s6: click[buy now] -> Purchased: ASIN=B09P39QN2W (I Tackled 100 Day Of School Football Boy 100th Day School T-Shirt) | options={"color": "purple", "fit type": "women"} | score=0.9
```

### 3) B 版完整展示素材（完整行为骨架 + 结构性观测去重）
```text
### Candidate #5 [Stage D3 | page_scope=item_page]
Task: Find me machine wash men's dress shirts with polyester heathers, heathers cotton, cotton heather, needle sleeve, classic fit with color: purple, and fit type: women, and size: 4t, and price lower than 50.00 dollars
Task/Page scope tag: item_page | Fork ID: s49:q0:f5:d3 | Fork depth: 3
Outcomes: Branch A (no-card/left: subtree_val=1.0, success_leaves=1/1, rep_reward=1.000 (parsed_from_purchase_obs)) vs Branch B (with-card/right: subtree_val=0.0, success_leaves=0/1, rep_reward=0.900 (parsed_from_purchase_obs)) | delta=-1.0 | winner=left | source=interference
Fork added experience on Branch B: [step_000006] A suitable item shows the exact requested option labels, but clicking them leaves the page text unchanged. -> Select the exact requested label in each required group, then use Buy Now once the requirements are satisfied.
  Shared prefix (2 steps before fork, shown once):
    s1: <action>search[men's dress shirts, polyester heather, heather cotton, cotton heather, needle sleeve, classic fit, purple, women, size 4t, price less than 50]</action> -> [O1] 'Back to Search' [SEP] 'Page 1 (Total results: 50)' [SEP] 'Next >' [SEP] 'B09P39QN2W' [SEP] 'I Tackled 100 Day Of School Football Boy 100th Day School T-Shirt' [SEP] '$16.99' [SEP] 'B07JVVDJ6L' [SEP] 'Canadian Tuxedo T Shirt - Novelty Denim Tux T-Shirt' [SEP] '$19.99' [SEP] 'B09P7H5YK7' [SEP] 'It's In My DNA Palestinian Shirt Arabic Gifts Palestine Flag Tank Top' [SEP] '$19.99' [SEP] 'B07T3VMGDG' [SEP] 'Tuxedo Cat 4th of July Hat Patriotic Gift Adults Kids Raglan Baseball Tee' [SEP] '$23.99' [SEP] 'B09RVF4JP1' [SEP] 'Once Upon A Time Queen Born In 1982 T Shirts It Was Me Tank Top' [SEP] '$19.99' [SEP] 'B08HF132PN' [SEP] 'Flamingo Pink waterbird costume Gift Premium T-Shirt' [SEP] '$19.99' [SEP] 'B07DKGJR74' [SEP] 'Amazon Brand - Daily Ritual Women's 100% Cotton Oversized Fit V-Neck Pullover Sweater' [SEP] '$20.66 to $29.2' [SEP] 'B08226NDZW' [SEP] 'Disney Winnie The Pooh Tigger Upside Down Portrait Tank Top' [SEP] '$25.99' [SEP] 'B09Q8RD8YN' [SEP] 'Bungo Stray Anime Dogs Anime Character, Long Sleeve, Sweatshirt, Hoodie, T shirt' [SEP] '$19.99' [SEP] 'B07HRFSNL4' [SEP] 'Nautica Men's Solid Crew Neck Short-Sleeve Pocket T-Shirt' [SEP] '$16.05 to $40.98'
    s2: <action>click[b09p39qn2w]</action> -> [O2] 'Back to Search' [SEP] '< Prev' [SEP] 'fit type' [SEP] 'men' [SEP] 'women' [SEP] 'youth' [SEP] 'color' [SEP] 'black' [SEP] 'navy' [SEP] 'asphalt' [SEP] 'cranberry' [SEP] 'kelly green' [SEP] 'brown' [SEP] 'olive' [SEP] 'dark heather' [SEP] 'purple' [SEP] 'royal blue' [SEP] 'size' [SEP] 'small' [SEP] 'medium' [SEP] 'large' [SEP] 'x-large' [SEP] 'xx-large' [SEP] '3x-large' [SEP] '2t' [SEP] '3t' [SEP] '4t' [SEP] 'x-small' [SEP] 'I Tackled 100 Day Of School Football Boy 100th Day School T-Shirt' [SEP] 'Price: $16.99' [SEP] 'Rating: N.A.' [SEP] 'Description' [SEP] 'Features' [SEP] 'Reviews' [SEP] 'Buy Now'
  Fork state observation (depth=3): [same displayed text as O2]
  Branch A (no-card/left, 11 post-fork steps):
    s3: <action>click[women]</action> -> [same displayed text as O2]
    s4: <action>click[4t]</action> -> [same displayed text as O2]
    s5: <action>click[purple]</action> -> [same displayed text as O2]
    s6: <action>click[classic fit]</action> -> [same displayed text as O2]
    s7: <action>click[purple]</action> -> [same displayed text as O2]
    s8: <action>click[4t]</action> -> [same displayed text as O2]
    s9-s11 (x3): <action>click[purple]</action> -> [same displayed text as O2]
    s12: [INVALID] <think> To find machine wash men's dress shirts with polyester heather, heather cotton, cotton heather, needle sleeve, classic fit with color purple and fit type "women" size 4t, and price lower than 50.00 dollars, I need to filter the search results based on these specific attributes, considering the minimum price constraint. </think> <action>click[women] <action> -> [same displayed text as O2]
    s13: <action>click[buy now]</action> -> [O3] Thank you for shopping with us! [SEP] Your code: [SEP] None [SEP] (Paste it in your MTurk interface.) [SEP] Purchased [SEP] asin [SEP] B09P39QN2W [SEP] options [SEP] {"color": "purple", "fit type": "women", "size": "4t"} [SEP] attrs [SEP] None [SEP] category [SEP] None [SEP] query [SEP] None [SEP] product category [SEP] None [SEP] Target [SEP] asin [SEP] options [SEP] attrs [SEP] price upper [SEP] instuction text [SEP] category [SEP] product category [SEP] query [SEP] Goal [SEP] None [SEP] Reward [SEP] Your score (min 0.0, max 1.0) [SEP] 1.0 [SEP] Reward Details [SEP] None
  Branch B (with-card/right, 4 post-fork steps):
    @step 3 injected_exp: step_000006 (shown above)
    s3: <action>click[women]</action> -> [same displayed text as O2]
    s4: <action>click[b09p39qn2w]</action> -> [same displayed text as O2]
    s5: <action>click[purple]</action> -> [same displayed text as O2]
    s6: <action>click[buy now]</action> -> [O4] Thank you for shopping with us! [SEP] Your code: [SEP] None [SEP] (Paste it in your MTurk interface.) [SEP] Purchased [SEP] asin [SEP] B09P39QN2W [SEP] options [SEP] {"color": "purple", "fit type": "women"} [SEP] attrs [SEP] None [SEP] category [SEP] None [SEP] query [SEP] None [SEP] product category [SEP] None [SEP] Target [SEP] asin [SEP] options [SEP] attrs [SEP] price upper [SEP] instuction text [SEP] category [SEP] product category [SEP] query [SEP] Goal [SEP] None [SEP] Reward [SEP] Your score (min 0.0, max 1.0) [SEP] 0.9 [SEP] Reward Details [SEP] None
```

## Search-QA S10 Example 5 (`search_qa_S10`, `fork_id=s9:q254:fork:R`, `depth=2`)

- **A 版字符 / 估算 Token**：`4721` chars / `~1321` tokens
- **B 版字符 / 估算 Token**：`5557` chars / `~1554` tokens（相对 A `1.18x`）
- **B 版去重统计**：原始双分支动作 `5` 步 → 共享前缀去重后 `4` 步 → 连续重复段合并后 `4` 行；原始观测 `3` 次 → 精确文本去重后 `2` 个唯一观测（观测字符 `6509` → `4345`，压缩 `33.2%`）。

### 1) 原始历史轨迹骨架（全部原始步数与动作、观测长度）
- Left (Branch A, no-card): `2` steps | Right (Branch B, with-card): `3` steps | Shared prefix: `1` steps
```text
LEFT (2 steps):
  L s01 [d=1 valid=False exp=[]]: <search>name of st. petersburg after soviet renaming</search> -> (len=2164) <information>{"result": "Doc 1: \"Saint Petersburg\"\nadmirer of everything German, Peter the Great originally named the city, Sankt-Peterbu...
  L s02 [d=2 valid=True exp=[]]: <answer>Leningrad</answer> -> (len=0) 
RIGHT (3 steps):
  R s01 [d=1 valid=False exp=[]]: <search>name of st. petersburg after soviet renaming</search> -> (len=2164) <information>{"result": "Doc 1: \"Saint Petersburg\"\nadmirer of everything German, Peter the Great originally named the city, Sankt-Peterbu...
  R s02 [d=2 valid=True exp=['step_000002']]: <search>when was saint petersburg renamed to leningrad</search> -> (len=2181) <information>{"result": "Doc 1: \"Saint Petersburg\"\nadmirer of everything German, Peter the Great originally named the city, Sankt-Peterbu...
  R s03 [d=3 valid=True exp=[]]: <answer>Saint Petersburg</answer> -> (len=0) 
```

### 2) A 版实际展示素材（现役 V0 格式化）
```text
Example 5:
Question: what name was the city of st. petersburg renamed a second time?
Injected on Branch B: [step_000002] A prior search used an incorrect entity name or an ambiguous attribute phrase despite earlier evidence identifying the entity. -> Use the verified entity name and the exact requested attribute in the next query.
Outcome note: both branches have winning leaves (1/1 vs 1/2).
Pre-fork history:
  T1 [fork state]: <search>name of st. petersburg after soviet renaming</search>
    Passages: Doc 1 (Saint Petersburg): admirer of everything German, Peter the Great originally named the city, Sankt-Peterburg (; note that the Russian name lacks the letter ""s"" between ""Peter"" and ""burg""). On 1 September 1914, after the outbreak of World War I, the Imperial government renamed the city Petrograd (), meaning ""Peter's city"", in order to expunge the German name ""Sankt"" and ""Burg"". On 26 January 1924, shortly after the death of Lenin, it was renamed to Leningrad (), meaning ""Lenin's City"". On 6 September 1991, the original name, Sankt-Peterburg, was returned. Today, in English the city is known as ""Saint Petersburg"". Local residents often
Doc 2 (Saint Petersburg): prefix 'Saint' was omitted, this act also changed the eponym and the ""patron"" of the city, from Apostle Peter to Peter the Great, its founder. After the October Revolution the name ""Red Petrograd"" (""Красный Петроград"") was often used in newspapers and other prints until the city was renamed ""Leningrad"" in January 1924. A referendum on reversing the renaming of ""Leningrad"" was held on 12 June 1991, with 54.86% of voters (with a turnout of 65%) supporting """"Saint Petersburg"""". Renaming the city ""Petrograd"" was not an option. This change officially took effect on 6 September 1991. Meanwhile, the oblast whose administrative
Doc 3 (Toponymy): monopoly to name aspire to engrave their ideological views in the social space. Similarly, the revisionist practice of renaming streets, as both the celebration of triumph and the repudiation of the old regime is another issue of toponymy. Also, in the context of Slavic nationalism, the name of Saint Petersburg was changed to the more Slavic sounding ""Petrograd"" from 1914 to 1924, then to ""Leningrad"" following the death of Vladimir Lenin and back to ""Saint-Peterburg"" in 1991 after the fall of the Soviet Union. After 1830, in the wake of the Greek War of Independence and the establishment of an
Branch A (no-card, higher-return, leaf_win=1/1, val=1.0000):
  T2: <answer>Leningrad</answer>
Branch B (with-card/alt, lower-return, leaf_win=1/2, val=0.5000):
  T2: <search>when was saint petersburg renamed to leningrad</search>
    Passages: Doc 1 (Saint Petersburg): admirer of everything German, Peter the Great originally named the city, Sankt-Peterburg (; note that the Russian name lacks the letter ""s"" between ""Peter"" and ""burg""). On 1 September 1914, after the outbreak of World War I, the Imperial government renamed the city Petrograd (), meaning ""Peter's city"", in order to expunge the German name ""Sankt"" and ""Burg"". On 26 January 1924, shortly after the death of Lenin, it was renamed to Leningrad (), meaning ""Lenin's City"". On 6 September 1991, the original name, Sankt-Peterburg, was returned. Today, in English the city is known as ""Saint Petersburg"". Local residents often
Doc 2 (Saint Petersburg): and invasion. On 12 March 1918, the Soviets transferred the government to Moscow, to keep it away from the state border. During the ensuing Civil War, in 1919 general Yudenich advancing from Estonia repeated the attempt to capture the city, but Leon Trotsky mobilized the army and forced him to retreat. On 26 January 1924, five days after Lenin's death, Petrograd was renamed ""Leningrad"". Later some streets and other toponyms were renamed accordingly. The city has over 230 places associated with the life and activities of Lenin. Some of them were turned into museums, including the cruiser ""Aurora"" – a
Doc 3 (Saint Petersburg): prefix 'Saint' was omitted, this act also changed the eponym and the ""patron"" of the city, from Apostle Peter to Peter the Great, its founder. After the October Revolution the name ""Red Petrograd"" (""Красный Петроград"") was often used in newspapers and other prints until the city was renamed ""Leningrad"" in January 1924. A referendum on reversing the renaming of ""Leningrad"" was held on 12 June 1991, with 54.86% of voters (with a turnout of 65%) supporting """"Saint Petersburg"""". Renaming the city ""Petrograd"" was not an option. This change officially took effect on 6 September 1991. Meanwhile, the oblast whose administrative
  T3: <answer>Saint Petersburg</answer>
```

### 3) B 版完整展示素材（完整行为骨架 + 结构性观测去重）
```text
Example 5:
Task: what name was the city of st. petersburg renamed a second time?
Task/Page scope tag: nq | Fork ID: s9:q254:fork:R | Fork depth: 2
Outcomes: Branch A (no-card/left: subtree_val=1.0, success_leaves=1/1, rep_reward=1.0 (rep=winning_leaf)) vs Branch B (with-card/right: subtree_val=0.5, success_leaves=1/2, rep_reward=0.0 (rep=losing_leaf)) | delta=-0.5 | winner=left | source=interference
Fork added experience on Branch B: [step_000002] A prior search used an incorrect entity name or an ambiguous attribute phrase despite earlier evidence identifying the entity. -> Use the verified entity name and the exact requested attribute in the next query.
  Shared prefix (1 steps before fork, shown once):
    s1: [INVALID] <search>name of st. petersburg after soviet renaming</search> -> [O1] <information>{"result": "Doc 1: \"Saint Petersburg\"\nadmirer of everything German, Peter the Great originally named the city, Sankt-Peterburg (; note that the Russian name lacks the letter \"\"s\"\" between \"\"Peter\"\" and \"\"burg\"\"). On 1 September 1914, after the outbreak of World War I, the Imperial government renamed the city Petrograd (), meaning \"\"Peter's city\"\", in order to expunge the German name \"\"Sankt\"\" and \"\"Burg\"\". On 26 January 1924, shortly after the death of Lenin, it was renamed to Leningrad (), meaning \"\"Lenin's City\"\". On 6 September 1991, the original name, Sankt-Peterburg, was returned. Today, in English the city is known as \"\"Saint Petersburg\"\". Local residents often\nDoc 2: \"Saint Petersburg\"\nprefix 'Saint' was omitted, this act also changed the eponym and the \"\"patron\"\" of the city, from Apostle Peter to Peter the Great, its founder. After the October Revolution the name \"\"Red Petrograd\"\" (\"\"\u041a\u0440\u0430\u0441\u043d\u044b\u0439 \u041f\u0435\u0442\u0440\u043e\u0433\u0440\u0430\u0434\"\") was often used in newspapers and other prints until the city was renamed \"\"Leningrad\"\" in January 1924. A referendum on reversing the renaming of \"\"Leningrad\"\" was held on 12 June 1991, with 54.86% of voters (with a turnout of 65%) supporting \"\"\"\"Saint Petersburg\"\"\"\". Renaming the city \"\"Petrograd\"\" was not an option. This change officially took effect on 6 September 1991. Meanwhile, the oblast whose administrative\nDoc 3: Toponymy\nmonopoly to name aspire to engrave their ideological views in the social space. Similarly, the revisionist practice of renaming streets, as both the celebration of triumph and the repudiation of the old regime is another issue of toponymy. Also, in the context of Slavic nationalism, the name of Saint Petersburg was changed to the more Slavic sounding \"\"Petrograd\"\" from 1914 to 1924, then to \"\"Leningrad\"\" following the death of Vladimir Lenin and back to \"\"Saint-Peterburg\"\" in 1991 after the fall of the Soviet Union. After 1830, in the wake of the Greek War of Independence and the establishment of an\n"}</information>
  Fork state observation (depth=2): [same displayed text as O1]
  Branch A (no-card/left, 1 post-fork steps):
    s2: <answer>Leningrad</answer> -> (no observation)
  Branch B (with-card/right, 2 post-fork steps):
    @step 2 injected_exp: step_000002 (shown above)
    s2: <search>when was saint petersburg renamed to leningrad</search> -> [O2] <information>{"result": "Doc 1: \"Saint Petersburg\"\nadmirer of everything German, Peter the Great originally named the city, Sankt-Peterburg (; note that the Russian name lacks the letter \"\"s\"\" between \"\"Peter\"\" and \"\"burg\"\"). On 1 September 1914, after the outbreak of World War I, the Imperial government renamed the city Petrograd (), meaning \"\"Peter's city\"\", in order to expunge the German name \"\"Sankt\"\" and \"\"Burg\"\". On 26 January 1924, shortly after the death of Lenin, it was renamed to Leningrad (), meaning \"\"Lenin's City\"\". On 6 September 1991, the original name, Sankt-Peterburg, was returned. Today, in English the city is known as \"\"Saint Petersburg\"\". Local residents often\nDoc 2: \"Saint Petersburg\"\nand invasion. On 12 March 1918, the Soviets transferred the government to Moscow, to keep it away from the state border. During the ensuing Civil War, in 1919 general Yudenich advancing from Estonia repeated the attempt to capture the city, but Leon Trotsky mobilized the army and forced him to retreat. On 26 January 1924, five days after Lenin's death, Petrograd was renamed \"\"Leningrad\"\". Later some streets and other toponyms were renamed accordingly. The city has over 230 places associated with the life and activities of Lenin. Some of them were turned into museums, including the cruiser \"\"Aurora\"\" \u2013 a\nDoc 3: \"Saint Petersburg\"\nprefix 'Saint' was omitted, this act also changed the eponym and the \"\"patron\"\" of the city, from Apostle Peter to Peter the Great, its founder. After the October Revolution the name \"\"Red Petrograd\"\" (\"\"\u041a\u0440\u0430\u0441\u043d\u044b\u0439 \u041f\u0435\u0442\u0440\u043e\u0433\u0440\u0430\u0434\"\") was often used in newspapers and other prints until the city was renamed \"\"Leningrad\"\" in January 1924. A referendum on reversing the renaming of \"\"Leningrad\"\" was held on 12 June 1991, with 54.86% of voters (with a turnout of 65%) supporting \"\"\"\"Saint Petersburg\"\"\"\". Renaming the city \"\"Petrograd\"\" was not an option. This change officially took effect on 6 September 1991. Meanwhile, the oblast whose administrative\n"}</information>
    s3: <answer>Saint Petersburg</answer> -> (no observation)
```

