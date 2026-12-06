import json
from pathlib import Path

BASE = Path(r"C:\Users\12538\Documents\Codex\2026-11-30\ai-1-2-3-4-5\work\tree-edge-hub\external_reviews\exp010_retrieval_repr")
blind_idx = json.loads((BASE / "blind_index.json").read_text(encoding="utf-8"))

# Strictly blinded applicability labels (assigned from blind_*.txt + full_queries_*.txt ONLY,
# without seeing A/B/C/D method, similarity score, utility, or rank):
# 2 = 明确适用 (clearly applicable to this query/state)
# 1 = 部分相关但条件不足 (partially relevant / generic or condition not yet confirmed)
# 0 = 不适用或具有潜在干扰 (inapplicable or potentially misleading/distracting)

LABELS = {
    # ================= ALFWORLD (40 pairs) =================
    "alf_000": 0,  # hot egg in sidetable, obs="You cool the egg 1"; card says "Heating has succeeded"
    "alf_001": 2,  # find two book, obs="pick up book 2"; card: object held during two-obj placement
    "alf_002": 2,  # put clean kettle in stoveburner; card: clean object and deliver
    "alf_003": 2,  # put spraybottle in toilet (pick); card: target held, only delivery remains
    "alf_004": 2,  # find two saltshaker; card: two instances at one destination
    "alf_005": 0,  # put spraybottle in toilet; card: destination is an appliance (toilet is not a processing appliance)
    "alf_006": 0,  # hot egg in sidetable, obs="cool egg"; card: heating succeeded & dest is fridge
    "alf_007": 2,  # look at alarmclock under desklamp; card: examine under lamp
    "alf_008": 2,  # cool pan -> diningtable; card: cool and place
    "alf_009": 2,  # put soapbottle on toilet (pick); card: target held, only delivery remains
    "alf_010": 2,  # look at statue under desklamp; card: examine under lamp
    "alf_011": 2,  # put cellphone on desk (pick); card: target held, only delivery remains
    "alf_012": 2,  # heat plate -> fridge (pick), at fridge; card: target held, heating not confirmed -> go to microwave
    "alf_013": 1,  # find two alarmclock (pick); card assumes another matching object is ALREADY in destination (unconfirmed)
    "alf_014": 2,  # put cellphone on desk; card: simple placement
    "alf_015": 2,  # heat egg -> garbagecan (pick), at microwave; card: target held, heating not confirmed
    "alf_016": 2,  # clean tomato -> fridge (pick); card: target picked up, requires cleaning
    "alf_017": 2,  # find two saltshaker, obs="move saltshaker 1 to drawer 1"; card: one placed, second needed
    "alf_018": 1,  # find two book, obs="pick up book 2"; card assumes first is already in destination (unconfirmed)
    "alf_019": 0,  # put cellphone on desk; card: destination is an appliance (desk is not)
    "alf_020": 2,  # clean soapbar -> toilet (pick), at toilet; card: target picked up, requires cleaning
    "alf_021": 2,  # examine keychain with desklamp; card: examine under lamp
    "alf_022": 2,  # put candle on cabinet; card: simple placement
    "alf_023": 2,  # cool pan -> diningtable (pick), at diningtable; card: target picked up, requires cooling
    "alf_024": 2,  # heat plate -> fridge; card: heated object at destination
    "alf_025": 2,  # put hot mug in coffeemachine; card: heated object at destination
    "alf_026": 2,  # find two alarmclock (pick); card: object held during two-obj task, delivery unfinished
    "alf_027": 2,  # heat egg -> fridge (pick), at fridge; card: target picked up, still requires heating
    "alf_028": 2,  # put two spraybottle in garbagecan; card: two instances at one destination
    "alf_029": 2,  # heat plate -> countertop; card: heating and placing
    "alf_030": 2,  # hot potato -> garbagecan (pick); card: target picked up, requires heating
    "alf_031": 2,  # heat potato -> sidetable (pick), at microwave; card: target picked up, requires heating
    "alf_032": 2,  # cool pan -> stoveburner; card: cool and place
    "alf_033": 2,  # cool cup -> cabinet; card: cool and place
    "alf_034": 2,  # put tomato on microwave; card: simple placement
    "alf_035": 2,  # examine bowl with desklamp; card: examine under lamp
    "alf_036": 2,  # put cd in diningtable; card: simple placement
    "alf_037": 2,  # put two spraybottle in garbagecan (pick), at empty garbagecan; card: held, awaits delivery
    "alf_038": 0,  # put two spraybottle in garbagecan, obs="you see nothing"; card says receptacle visibly contains a matching object
    "alf_039": 2,  # heat egg -> fridge; card: heat and place

    # ================= WEBSHOP (122 pairs) =================
    "web_000": 2,  # T_S50_7 (3 opts + price) | task_000002 (multi opts + price)
    "web_001": 1,  # S_S130_q7_t2 (item_page: has size:large, color:black, NO fit type visible in snippet; t2=first view, not yet clicked) | step_000015 (options clicked, unchanged)
    "web_002": 0,  # S_S10_q14_t3 (item_page: Alegria Women's, lacks size:10 and color:black1901!) | step_000004 (all requested options clicked on suitable item)
    "web_003": 0,  # S_S130_q2_t1 (search_results: women's tops, no unit amount in goal) | step_000022 (unit amount vs flavor)
    "web_004": 1,  # S_S50_q2_t8 (search_results: projector + spy camera; no failed click shown) | step_000005 (click target absent/unchanged)
    "web_005": 2,  # T_S130_14 (2 opts + price) | task_000012 (selectable opts + budget)
    "web_006": 2,  # T_S130_16 (3 opts + price) | task_000012
    "web_007": 1,  # S_S50_q12_t1 (search_results: t-shirts; no failed click shown) | step_000005
    "web_008": 2,  # S_S130_q11_t4 (init at t4 after returning) | step_000027 (Search page visible after unsuccessful inspection, shorten query)
    "web_009": 2,  # S_S130_q11_t4 (init at t4) | step_000017 (shows only Search after returning)
    "web_010": 2,  # S_S50_q6_t2 (item_page: wants c2-green, page shows a1/a2/a3 colors only -> missing c2-green!) | step_000003 (lacks required choice)
    "web_011": 2,  # S_S130_q1_t4 (init at t4) | step_000017
    "web_012": 2,  # S_S130_q9_t6 (item_page at t6: HAS style:dash and color:dash kit!) | step_000015 (all options visible, clicking leaves text unchanged)
    "web_013": 1,  # T_S130_14 (loose fit women's tops, generic attrs) | task_000009 (distinguishing req like official licensing)
    "web_014": 2,  # T_S50_1 (bright white, 5x) | task_000003 (exact variant labels)
    "web_015": 2,  # T_S130_1 (color: multi 4 -> unusual variant label!) | task_000010
    "web_016": 1,  # T_S130_16 (color: taupe, rectangular, 7 ft 9 in x 10 ft 8 in) | task_000010
    "web_017": 2,  # S_S50_q2_t12 (init at t12 after returning) | step_000008 (Search page after returning)
    "web_018": 1,  # T_S130_4 (only 1 selectable option: color: blue-donut) | task_000013 (multiple selectable options)
    "web_019": 2,  # S_S10_q14_t3 (item_page lacks size:10 and color:black1901) | step_000003 (lacks required choice)
    "web_020": 2,  # T_S50_7 (black-gray, runner, 5 ft 2 in x 7 ft 4 in -> visually similar size/color labels) | task_000003
    "web_021": 2,  # S_S130_q9_t6 (item_page: style:dash vs squeeze/vent/windshield, color:dash kit vs windshield kit) | step_000025 (explicit option vs descriptive alt)
    "web_022": 0,  # S_S10_q11_t8 (item_page: HAS a2-yellow visible!) | step_000003 (lacks required choice)
    "web_023": 2,  # S_S130_q10_t1 (search_results: 1st is Women's Tops, 2nd is Men's Long Sleeve Undershirt -> explicit contradiction!) | step_000013
    "web_024": 2,  # T_S50_8 (gray, x-large, <50) | task_000002
    "web_025": 2,  # T_S10_10 | task_000001
    "web_026": 1,  # S_S50_q8_t5 (item_page: has size 5 ft 2 in x 7 ft 4 in and shape runner; color truncated, possibly missing) | step_000003
    "web_027": 1,  # S_S50_q8_t1 (search_results: area rug + fake palm tree; no failed click) | step_000005
    "web_028": 2,  # T_S130_13 (color: a2-white -> unusual coded variant!) | task_000010
    "web_029": 2,  # S_S50_q8_t5 (item_page: shows size 5 ft 2 in x 7 ft 4 in and item shape runner across multiple groups) | step_000010
    "web_030": 2,  # T_S130_11 (black, men, large, <30) | task_000012
    "web_031": 1,  # S_S130_q10_t1 (search_results; no failed click) | step_000005
    "web_032": 2,  # T_S130_10 (size: 32w x 30l -> specific formatted label) | task_000010
    "web_033": 2,  # T_S130_4 (color: blue-donut -> unusual variant label!) | task_000010
    "web_034": 2,  # S_S130_q10_t1 (search_results: B09NPML43M Womens Short Sleeve Tops $1.01-$1.74 plausible!) | step_000001
    "web_035": 1,  # T_S130_1 (men's sleep & lounge, generic) | task_000009 (distinguishing req like official licensing)
    "web_036": 1,  # S_S130_q10_t1 (1st result IS plausible match, 2nd contradicts) | step_000019 (higher-ranked contradicts)
    "web_037": 2,  # T_S130_14 (2 opts + price) | task_000013
    "web_038": 1,  # S_S130_q1_t5 (item_page: has 7 ft 9 in x 10 ft 8 in and rectangular; no descriptive-echo competing label visible) | step_000025
    "web_039": 2,  # T_S130_1 (2 opts + price) | task_000014
    "web_040": 0,  # S_S10_q14_t3 (item_page: lacks size:10 and black1901, wrong gender!) | step_000002 (current product within budget & includes choices)
    "web_041": 2,  # T_S130_4 (selectable option + budget) | task_000012
    "web_042": 2,  # T_S130_16 (3 opts + price) | task_000013
    "web_043": 2,  # S_S50_q12_t1 (search_results: Mens Cotton Crew Neck Short Sleeve T-Shirts Mix Colors Bulk, plausible!) | step_000001
    "web_044": 1,  # T_S130_11 (generic shirt attrs) | task_000009
    "web_045": 1,  # T_S130_8 (generic polo attrs) | task_000009
    "web_046": 2,  # S_S10_q11_t8 (item_page at t8: has a2-yellow, late turn) | step_000004 (all options clicked, page unchanged)
    "web_047": 2,  # T_S130_11 (3 opts + price) | task_000014
    "web_048": 2,  # T_S130_10 (2 opts + price) | task_000012
    "web_049": 1,  # S_S130_q1_t5 (item_page: size & shape present, color truncated) | step_000003
    "web_050": 2,  # S_S130_q2_t1 (search_results: 1st is Bike Shorts, 2nd is Men's Pajama -> higher-ranked contradict!) | step_000019
    "web_051": 2,  # S_S10_q5_t1 (search_results: 2nd is Men's Polo/T-Shirt $10.99 plausible) | step_000001
    "web_052": 1,  # T_S50_8 (gray, x-large - standard labels) | task_000003 (exact variant labels with visually similar alts)
    "web_053": 2,  # S_S50_q8_t1 (search_results: 1st is Area Rug 5'2"x7'4" $33.98-$44.99 plausible) | step_000001
    "web_054": 2,  # S_S50_q2_t8 (search_results: 2nd is Mini Spy Camera 1080P HD plausible) | step_000001
    "web_055": 1,  # S_S130_q11_t4 (init at t4; no malformed syntax error visible) | step_000026
    "web_056": 2,  # T_S50_4 (green braided, 20-pack) | task_000003
    "web_057": 2,  # T_S130_8 (2 opts + price) | task_000013
    "web_058": 2,  # S_S130_q1_t4 (init at t4 after returning) | step_000027
    "web_059": 1,  # T_S130_10 (generic jeans) | task_000009
    "web_060": 2,  # T_S10_6 | task_000001
    "web_061": 1,  # S_S130_q1_t6 (1st result IS Area Rug plausible, 2nd is Photo Backdrop) | step_000019
    "web_062": 2,  # S_S50_q13_t3 (item_page: wants color:white, only blue/grey colors listed -> missing!) | step_000003
    "web_063": 2,  # T_S130_11 (3 opts + price) | task_000013
    "web_064": 1,  # T_S130_8 (forest green, 5x-large - normal labels) | task_000010 (unusual variant label)
    "web_065": 2,  # T_S130_1 (2 opts + price) | task_000013
    "web_066": 1,  # T_S50_14 (black, women, xx-large) | task_000003
    "web_067": 0,  # S_S50_q13_t3 (item_page: lacks color:white!) | step_000010 (displays requested choices across groups)
    "web_068": 2,  # T_S50_12 (2 opts + price) | task_000002
    "web_069": 0,  # S_S50_q6_t2 (item_page: lacks color:c2-green!) | step_000006 (suitable item shows exact requested labels)
    "web_070": 2,  # T_S130_16 (3 opts + price) | task_000014
    "web_071": 2,  # T_S50_15 (3 opts + price) | task_000002
    "web_072": 2,  # T_S130_14 (2 opts + price) | task_000014
    "web_073": 2,  # T_S130_10 (2 opts + price) | task_000013
    "web_074": 2,  # T_S130_8 (2 opts + price) | task_000012
    "web_075": 2,  # T_S50_6 (color: c2-green -> coded label with visually similar alts!) | task_000003
    "web_076": 2,  # T_S130_8 (2 opts + price) | task_000014
    "web_077": 2,  # S_S130_q1_t5 (item_page: shows size 7 ft 9 in x 10 ft 8 in and rectangular) | step_000010
    "web_078": 2,  # S_S130_q7_t2 (item_page: shows size:large and color:black) | step_000010
    "web_079": 1,  # S_S130_q7_t2 (no descriptive-echo competing label visible) | step_000025
    "web_080": 2,  # S_S130_q1_t5 (compound size label '7 ft 9 in x 10 ft 8 in'!) | step_000014
    "web_081": 2,  # T_S50_4 (2 opts + price) | task_000002
    "web_082": 0,  # S_S130_q9_t6 (item_page HAS both style:dash and color:dash kit!) | step_000003 (lacks required choice)
    "web_083": 2,  # T_S130_10 (2 opts + price) | task_000014
    "web_084": 2,  # S_S130_q1_t6 (search_results: 1st is Area Rug plausible) | step_000001
    "web_085": 1,  # T_S130_11 (black, men, large - standard labels) | task_000010 (unusual variant label)
    "web_086": 2,  # T_S10_5 | task_000001
    "web_087": 1,  # S_S130_q2_t1 (search_results; no failed click) | step_000005
    "web_088": 0,  # S_S130_q1_t6 (furniture/rug, no unit amount/flavor) | step_000022
    "web_089": 1,  # T_S130_16 (home office furniture, generic) | task_000009
    "web_090": 1,  # S_S130_q2_t1 (visible top-2 results are Bike Shorts and Men's Pajama, not plausible tops) | step_000001
    "web_091": 1,  # T_S130_4 (only 1 selectable option: color: blue-donut) | task_000014 (multiple selectable options)
    "web_092": 1,  # S_S130_q7_t2 (has size:large and color:black; fit type:men not visible in snippet) | step_000003
    "web_093": 2,  # S_S130_q9_t6 (compound label 'dash kit'!) | step_000014
    "web_094": 2,  # S_S50_q2_t8 (search_results: 1st is Video Projector = unrelated product type!) | step_000009
    "web_095": 2,  # S_S130_q9_t6 (item_page: shows style:dash and color:dash kit) | step_000010
    "web_096": 2,  # T_S130_13 (2 opts + price) | task_000012
    "web_097": 2,  # S_S50_q8_t1 (search_results: 2nd is Artificial Palm Tree = unrelated product type!) | step_000009
    "web_098": 1,  # S_S130_q1_t5 (t5, options visible, unchanged text not confirmed) | step_000015
    "web_099": 1,  # S_S50_q12_t1 (both results are t-shirts/tees, not unrelated types) | step_000009
    "web_100": 2,  # S_S10_q11_t8 (item_page: has a2-yellow) | step_000002
    "web_101": 2,  # T_S130_13 (2 opts + price) | task_000013
    "web_102": 1,  # T_S130_13 (women's tops, generic) | task_000009
    "web_103": 2,  # S_S130_q1_t6 (search_results: 2nd is Photo Backdrop, contradicts furniture/rug) | step_000013
    "web_104": 1,  # S_S130_q1_t4 (init at t4; no malformed syntax error visible) | step_000026
    "web_105": 2,  # T_S50_15 (dark heather, women, xx-large) | task_000003
    "web_106": 2,  # T_S130_4 (teeth whitening children's dental care for sensitive teeth -> distinguishing requirement) | task_000009
    "web_107": 0,  # S_S50_q13_t3 (item_page lacks color:white!) | step_000006 (suitable item shows exact labels)
    "web_108": 2,  # T_S50_14 (3 opts + price) | task_000002
    "web_109": 0,  # S_S50_q6_t2 (item_page lacks color:c2-green!) | step_000010 (displays requested choices)
    "web_110": 1,  # S_S130_q7_t2 (simple labels 'black', 'large') | step_000014 (compound labels)
    "web_111": 2,  # S_S50_q15_t1 (init at t1) | step_000008 (Search page visible, submit complete search)
    "web_112": 2,  # T_S50_6 (2 opts + price) | task_000002
    "web_113": 2,  # S_S130_q2_t1 (search_results: Bike Shorts & Men's Pajama contradict women's tops!) | step_000013
    "web_114": 2,  # T_S50_1 (2 opts + price) | task_000002
    "web_115": 2,  # T_S130_13 (2 opts + price) | task_000014
    "web_116": 2,  # T_S130_14 (color: c5-red -> unusual coded variant!) | task_000010
    "web_117": 2,  # T_S130_1 (2 opts + price) | task_000012
    "web_118": 0,  # S_S130_q10_t1 (women's tops, no unit amount) | step_000022
    "web_119": 2,  # T_S10_2 | task_000001
    "web_120": 2,  # T_S50_12 (monaco blue, x-small) | task_000003
    "web_121": 2,  # S_S50_q8_t5 (item_page at t5: shows size & shape) | step_000006

    # ================= SEARCH-QA (250 pairs) =================
    "sea_000": 2,  # T_S100_11 (Monster House film -> also Discovery TV program) | task_000009 (entity via named work/clues)
    "sea_001": 0,  # S_S100_43 (HTGAWM s4 frank) | step_000021 (asks for creator, not character)
    "sea_002": 0,  # T_S100_28 (uncontacted peoples / Terra Indigena) | task_000018 (geographic assoc of subject's attribute)
    "sea_003": 0,  # S_S50_22 (tracheotomy - search ALREADY succeeded!) | step_000002 (prior search used incorrect entity name)
    "sea_004": 0,  # S_S50_22 (tracheotomy) | step_000003 (work + person's contribution)
    "sea_005": 0,  # T_S10_5 (industrialist w/ state park in RI) | task_000004 (facility owner before transition)
    "sea_006": 2,  # T_S50_51 (album -> guest record producer -> founded what label) | task_000002 (intermediate person -> organization)
    "sea_007": 0,  # T_S10_21 (St. Petersburg renamed 2nd time) | task_000002 (intermediate person -> org)
    "sea_008": 0,  # S_S10_12 (Eli Whitney -> Colt State Park) | step_000003 (work + component credit)
    "sea_009": 0,  # T_S50_51 (record producer -> label) | task_000011 (character's name in work)
    "sea_010": 0,  # S_S50_60 (Dodgers Pedro Martinez trade) | step_000021 (work's creator)
    "sea_011": 2,  # T_S50_51 (album -> record producer -> label) | task_000009 (entity via named work + downstream attr)
    "sea_012": 1,  # S_S10_12 (prior search guessed wrong entity Eli Whitney, though no earlier evidence identified Samuel Slater) | step_000002
    "sea_013": 1,  # T_S100_39 (who did Forest Whitaker play in Black Panther - direct casting, not via another character) | task_000029
    "sea_014": 0,  # T_S50_23 (most World Series) | task_000011 (character's name in work)
    "sea_015": 1,  # T_S50_40 (who is Tom married to in Great Gatsby - asks for spouse, not spouse's attribute) | task_000012
    "sea_016": 0,  # T_S100_11 (Monster House) | task_000027 (geographic feature near transport facility)
    "sea_017": 0,  # S_S100_43 (HTGAWM s4 frank) | step_000042 (next recurring event host)
    "sea_018": 0,  # S_S100_123 (Vladimir Yaroshenko -> choreographer -> how many years) | step_000055 (character played by performer)
    "sea_019": 0,  # T_S10_21 (St. Petersburg) | task_000004 (facility owner before transition)
    "sea_020": 0,  # S_S100_41 (Sweet Baby songwriter -> already found Cris Morena!) | step_000026 (performer w/ several productions)
    "sea_021": 0,  # T_S100_11 (Monster House) | task_000004 (facility owner)
    "sea_022": 0,  # S_S50_28 (Italian composer 1925) | step_000022 (other entity besides excluded one)
    "sea_023": 0,  # T_S50_44 (South Korean actor in 2015 TV series) | task_000015 (which named candidate most recently)
    "sea_024": 1,  # T_S100_39 (Forest Whitaker in Black Panther) | task_000019 (entity via relation -> attribute)
    "sea_025": 0,  # S_S10_45 (Madrugada & Birds of Satan common genre) | step_000005 (broad ranking searches)
    "sea_026": 0,  # T_S50_40 (Great Gatsby) | task_000008 (invention attribution)
    "sea_027": 0,  # S_S50_106 (Poncha ingredient -> ALREADY answered aguardente de cana!) | step_000027 (intermediate entity -> downstream lookup)
    "sea_028": 0,  # T_S100_34 (cost of first Harry Potter movie - direct attribute) | task_000019 (follow relation to different entity)
    "sea_029": 2,  # T_S100_16 (In "A Short Drink from a Certain Fountain" -> famous spring) | task_000009 (entity via named work/clues)
    "sea_030": 1,  # T_S100_31 (Beauty and the Beast actor -> role in M*A*S*H; casting question via another work, not another character) | task_000029
    "sea_031": 0,  # T_S50_33 (when did Tomb of the Unknown Soldier start - not a creative work) | task_000006
    "sea_032": 0,  # S_S100_41 (Sweet Baby songwriter) | step_000056 (career total)
    "sea_033": 0,  # S_S50_31 (Rand Hummel / Deering NH -> Hillsborough County already found!) | step_000022 (exclude one entity)
    "sea_034": 1,  # S_S50_31 (Deering, NH is a town in Hillsborough County; asks for county, not municipality) | step_000023
    "sea_035": 2,  # S_S100_24 (where is Scandinavian coastal conifer located -> along the coast of Norway!) | step_000046 (location + enclosing region)
    "sea_036": 2,  # T_S100_28 (uncontacted peoples via Terra Indigena clues) | task_000009 (entity via clues)
    "sea_037": 0,  # S_S50_28 (Italian composer 1925) | step_000026 (performer w/ several productions)
    "sea_038": 1,  # T_S100_31 (actor in Beauty and the Beast & M*A*S*H - person not named, described by clues) | task_000014
    "sea_039": 2,  # T_S100_39 (Forest Whitaker in Black Panther) | task_000009 (entity via named work)
    "sea_040": 0,  # T_S50_23 (most World Series) | task_000003 (component of collaborative work)
    "sea_041": 0,  # T_S50_41 (band member replaced by Matthew Brunson - not a relative) | task_000012
    "sea_042": 1,  # T_S100_34 (cost of first Harry Potter movie) | task_000009
    "sea_043": 0,  # T_S100_11 (Monster House) | task_000023 (award subcategory)
    "sea_044": 0,  # S_S100_123 (Vladimir Yaroshenko -> choreographer -> years) | step_000037 (treat 'other' production)
    "sea_045": 0,  # S_S50_66 (Dragonheart dragon voice) | step_000017 (complete date)
    "sea_046": 0,  # T_S50_44 (South Korean actor in 2015 TV series - no person named!) | task_000014
    "sea_047": 0,  # T_S100_29 (Welsh DJ real name) | task_000011 (character's name in work)
    "sea_048": 2,  # T_S100_29 (Welsh DJ who visited Flex in Vienna -> real name) | task_000009 (entity via distinguishing clues)
    "sea_049": 1,  # T_S100_29 (Welsh DJ -> biographical clues, though name not given) | task_000014
    "sea_050": 0,  # T_S50_44 (South Korean actor) | task_000008 (invention)
    "sea_051": 0,  # S_S50_60 (Dodgers Pedro Martinez trade - not a contest/defeat) | step_000012
    "sea_052": 0,  # S_S50_69 (Dragonheart dragon voice - Sean Connery already in obs!) | step_000025 (original creator vs successor)
    "sea_053": 0,  # S_S100_41 (Sweet Baby songwriter) | step_000037 ('other' production)
    "sea_054": 0,  # T_S100_16 (famous spring) | task_000014 (person name ambiguity)
    "sea_055": 0,  # S_S50_106 (Poncha ingredient) | step_000024 (dates/origin event)
    "sea_056": 0,  # T_S50_22 (film adapted from novel written by William Goldman - medium IS explicit!) | task_000016
    "sea_057": 0,  # S_S50_69 (Dragonheart dragon voice) | step_000018 (yes/no shared condition)
    "sea_058": 0,  # S_S100_24 (Scandinavian coastal conifer -> obs already says coast of Norway, not a municipality) | step_000032
    "sea_059": 0,  # S_S100_51 (who created Infinity Watch + Guardians character) | step_000055 (character played by performer)
    "sea_060": 1,  # T_S100_31 (Beauty and the Beast + M*A*S*H) | task_000031 (biographical attr + relation to person)
    "sea_061": 0,  # S_S50_2 (Bosnia Croatia Serbia - first search was just broad, not wrong entity name) | step_000002
    "sea_062": 0,  # S_S50_31 (Deering NH county) | step_000021 (work's creator)
    "sea_063": 0,  # S_S100_43 (HTGAWM s4 frank - Charlie Weber/Frank Delfino ALREADY in obs!) | step_000006 (stalled intermediate person)
    "sea_064": 0,  # T_S100_39 (Forest Whitaker Black Panther) | task_000015 (recency comparison)
    "sea_065": 2,  # T_S50_41 (Crowbar band member replaced by Matthew Brunson -> birthdate!) | task_000002 (intermediate person -> attribute)
    "sea_066": 0,  # S_S100_89 (Anna Johansson -> St. Petersburg Imperial Ballet ALREADY found!) | step_000052 (narrow item lookup failed)
    "sea_067": 0,  # S_S50_66 (Dragonheart prequel returned instead of 1996 film) | step_000026 (performer w/ several productions)
    "sea_068": 0,  # T_S50_33 (Tomb of the Unknown Soldier) | task_000004 (facility owner before transition)
    "sea_069": 0,  # T_S50_23 (most World Series) | task_000008 (invention)
    "sea_070": 0,  # T_S100_39 (Forest Whitaker Black Panther) | task_000031 (biographical attr + relation)
    "sea_071": 0,  # S_S50_66 (Dragonheart) | step_000022 (exclude one entity)
    "sea_072": 0,  # T_S50_22 (what film adapted from novel) | task_000003 (who contributed component)
    "sea_073": 0,  # T_S100_28 (uncontacted peoples) | task_000022 (geographic range + ordinal)
    "sea_074": 0,  # S_S10_16 (Chief Zee + Willis McGahee; obs mentions Redskins for Chief Zee, hasn't checked McGahee; not a work title) | step_000001
    "sea_075": 1,  # T_S100_16 (work -> serum -> spring) | task_000019 (entity via relation -> attribute)
    "sea_076": 0,  # S_S50_31 (Deering NH county) | step_000026 (performer productions)
    "sea_077": 0,  # S_S100_121 (Vladimir Yaroshenko -> choreographer -> years) | step_000026 (performer productions)
    "sea_078": 2,  # T_S100_31 (character name in M*A*S*H via Beauty and the Beast actor) | task_000011 (character's name in work)
    "sea_079": 0,  # S_S50_28 (Italian composer 1925) | step_000003 (work title + component credit)
    "sea_080": 0,  # T_S100_34 (cost of first Harry Potter movie) | task_000016 (authorship medium)
    "sea_081": 0,  # T_S10_21 (St. Petersburg) | task_000003 (component of collaborative work)
    "sea_082": 0,  # T_S50_33 (Tomb of Unknown Soldier) | task_000007 (officeholder first tenure)
    "sea_083": 0,  # S_S50_22 (tracheotomy) | step_000022 (exclude one entity)
    "sea_084": 0,  # S_S100_6 (Grinderman & DIIV -> returned video game!) | step_000021 (repeated results match work & creator)
    "sea_085": 0,  # S_S100_51 (who created character - creator NOT identified yet!) | step_000011 (creator identified, attr missing)
    "sea_086": 1,  # T_S50_33 (Tomb of the Unknown Soldier start) | task_000009 (entity via clues)
    "sea_087": 0,  # T_S100_34 (Harry Potter cost) | task_000028 (originated technology)
    "sea_088": 0,  # S_S100_24 (Scandinavian coastal conifer map) | step_000017 (complete date)
    "sea_089": 0,  # T_S10_22 (Andre Benjamin 2008 film) | task_000004 (facility owner)
    "sea_090": 0,  # S_S100_121 (Vladimir Yaroshenko) | step_000047 (championship calendar vs season year)
    "sea_091": 0,  # T_S50_51 (record producer -> label) | task_000003 (who contributed component)
    "sea_092": 1,  # T_S100_11 (Monster House is both film & TV show; asks what TV show documented, not shared category) | task_000024
    "sea_093": 0,  # T_S50_33 (Tomb of Unknown Soldier) | task_000012 (person's relative)
    "sea_094": 0,  # T_S100_20 (Michael Jordan 60pt games) | task_000006 (informal timing -> creative work)
    "sea_095": 0,  # T_S100_28 (uncontacted peoples - no intermediate person) | task_000002
    "sea_096": 0,  # S_S100_89 (Anna Johansson ballet company) | step_000055 (character played by performer)
    "sea_097": 0,  # T_S100_16 (famous spring) | task_000026 (person's relative)
    "sea_098": 0,  # T_S50_44 (South Korean actor) | task_000012 (person's relative)
    "sea_099": 0,  # S_S50_22 (tracheotomy - already answered!) | step_000027 (intermediate entity)
    "sea_100": 0,  # S_S10_12 (Eli Whitney -> Colt State Park - WRONG entity!) | step_000001 (passages identify work)
    "sea_101": 0,  # S_S100_51 (Infinity Watch character creator) | step_000026 (performer productions)
    "sea_102": 0,  # T_S100_20 (how many 60pt games - not duration & capacity) | task_000021
    "sea_103": 0,  # S_S50_28 (which Italian composer - asks for person, not event!) | step_000019
    "sea_104": 0,  # S_S100_123 (Vladimir Yaroshenko -> choreographer Yury Grigorovich -> years; obs doesn't have years yet) | step_000056
    "sea_105": 2,  # T_S100_29 (Welsh DJ who visited Flex -> real name) | task_000002 (intermediate person -> attribute)
    "sea_106": 0,  # T_S100_20 (Michael Jordan 60pt games) | task_000015 (which named candidate most recently)
    "sea_107": 0,  # T_S100_39 (Forest Whitaker in Black Panther - direct casting, not intermediate person) | task_000002
    "sea_108": 0,  # S_S50_106 (Poncha ingredient) | step_000025 (original creator vs successor)
    "sea_109": 0,  # T_S50_44 (asks for actor, not character name) | task_000011
    "sea_110": 0,  # S_S50_66 (Dragonheart dragon voice) | step_000024 (dates/origin event)
    "sea_111": 0,  # S_S100_123 (Vladimir Yaroshenko -> choreographer -> years) | step_000026 (performer productions)
    "sea_112": 0,  # T_S100_11 (Monster House - not a timing question) | task_000006
    "sea_113": 0,  # S_S50_106 (Poncha ingredient) | step_000022 (exclude one entity)
    "sea_114": 1,  # S_S10_104 (Colorado House reps; obs gives 2014 reps, might be dated but relevant) | step_000004
    "sea_115": 0,  # S_S100_121 (Vladimir Yaroshenko) | step_000037 ('other' production)
    "sea_116": 0,  # S_S10_104 (Colorado House reps - not a work title) | step_000001
    "sea_117": 0,  # T_S100_34 (cost of Harry Potter - not a timing question) | task_000006
    "sea_118": 1,  # T_S10_22 (Andre Benjamin -> 2008 film; person is named, not intermediate) | task_000002
    "sea_119": 0,  # S_S50_2 (Bosnia Croatia Serbia) | step_000023 (facility municipality)
    "sea_120": 0,  # S_S50_66 (Dragonheart voice) | step_000019 (relationship/event vs participant)
    "sea_121": 0,  # S_S100_6 (Grinderman & DIIV -> returned video game) | step_000058 (item -> parent collection)
    "sea_122": 0,  # S_S100_6 (Grinderman & DIIV) | step_000012 (contest defeat)
    "sea_123": 0,  # S_S100_43 (HTGAWM s4 frank - obs IS about intended show!) | step_000048 (namesakes)
    "sea_124": 0,  # S_S50_60 (Dodgers Pedro Martinez) | step_000003 (work + component)
    "sea_125": 1,  # T_S50_23 (most World Series) | task_000009 (entity via clues)
    "sea_126": 1,  # S_S100_43 (HTGAWM s4 frank; obs already gives Charlie Weber/Frank Delfino) | step_000055
    "sea_127": 0,  # S_S50_28 (Italian composer 1925) | step_000025 (original creator vs successor)
    "sea_128": 0,  # T_S50_41 (Crowbar band member) | task_000015 (recency comparison)
    "sea_129": 1,  # T_S10_5 (asks for the industrialist himself, not an org associated with him) | task_000002
    "sea_130": 0,  # T_S10_34 (FA Cup 3rd round draw) | task_000004 (facility owner)
    "sea_131": 0,  # S_S10_16 (Chief Zee search wasn't wrong entity name) | step_000002
    "sea_132": 0,  # T_S100_16 (famous spring) | task_000031 (biographical attr + person)
    "sea_133": 0,  # T_S50_27 (Siena Saints former name - no intermediate person) | task_000002
    "sea_134": 0,  # S_S10_104 (Colorado House reps - no wrong entity name) | step_000002
    "sea_135": 0,  # T_S100_16 (famous spring, not character) | task_000011
    "sea_136": 0,  # S_S50_28 (Aldo Clementi -> returned Perdition play, NOT resolved!) | step_000021
    "sea_137": 0,  # T_S50_23 (most World Series) | task_000005 (biography subject)
    "sea_138": 0,  # S_S100_41 (Sweet Baby songwriter -> Cris Morena, not character) | step_000055
    "sea_139": 2,  # T_S50_44 (South Korean actor in 2015 TV series) | task_000009 (entity via clues)
    "sea_140": 0,  # T_S100_16 (famous spring) | task_000028 (originated technology)
    "sea_141": 0,  # S_S10_45 (Madrugada & Birds of Satan genre) | step_000003 (work + component)
    "sea_142": 0,  # S_S50_22 (tracheotomy) | step_000005 (ranking searches)
    "sea_143": 0,  # T_S50_23 (most World Series - not named candidates recency) | task_000015
    "sea_144": 0,  # S_S50_31 (Deering NH county - search SUCCEEDED!) | step_000002
    "sea_145": 0,  # T_S50_41 (Crowbar band member) | task_000008 (invention)
    "sea_146": 0,  # S_S100_6 (Grinderman & DIIV -> video game) | step_000039 (installment counts)
    "sea_147": 1,  # T_S100_29 (Welsh DJ who visited Flex in Vienna - location/activity clue, not relation to another person) | task_000031
    "sea_148": 0,  # S_S50_60 (Dodgers Pedro Martinez) | step_000026 (performer productions)
    "sea_149": 2,  # T_S50_41 (Crowbar band member replaced by Matthew Brunson -> birthdate) | task_000009 (entity via clues + downstream attr)
    "sea_150": 0,  # T_S10_34 (FA Cup draw) | task_000001 (person via work)
    "sea_151": 0,  # T_S100_16 (not a timing question) | task_000006
    "sea_152": 0,  # T_S100_29 (Welsh DJ) | task_000029 (casting character)
    "sea_153": 0,  # S_S100_89 (Anna Johansson ballet company) | step_000026 (performer productions)
    "sea_154": 0,  # T_S100_39 (Forest Whitaker Black Panther) | task_000021 (duration & capacity)
    "sea_155": 1,  # T_S100_29 (Welsh DJ real name) | task_000019 (entity via relation -> attr)
    "sea_156": 0,  # S_S50_22 (tracheotomy) | step_000012 (contest defeat)
    "sea_157": 0,  # T_S50_41 (Crowbar band member) | task_000007 (officeholder)
    "sea_158": 0,  # T_S50_23 (most World Series) | task_000016 (authorship)
    "sea_159": 0,  # T_S100_29 (Welsh DJ) | task_000025 (record holder)
    "sea_160": 0,  # S_S50_22 (tracheotomy) | step_000023 (facility municipality)
    "sea_161": 0,  # T_S50_33 (Tomb of Unknown Soldier) | task_000005 (biography)
    "sea_162": 0,  # S_S100_51 (Infinity Watch character creator) | step_000022 (exclude one entity)
    "sea_163": 0,  # S_S10_16 (Chief Zee + Willis McGahee) | step_000003 (work + component)
    "sea_164": 1,  # S_S10_16 (obs mentions Redskins for Chief Zee, hasn't confirmed McGahee yet) | step_000004
    "sea_165": 0,  # T_S50_44 (South Korean actor) | task_000005 (biography)
    "sea_166": 0,  # S_S100_89 (St. Petersburg Imperial Ballet -> Mariinsky Ballet, not an abbreviation) | step_000041
    "sea_167": 0,  # S_S100_43 (HTGAWM s4 frank) | step_000026 (performer w/ several productions)
    "sea_168": 0,  # S_S100_6 (Grinderman & DIIV -> video game) | step_000059 (competitions/event format)
    "sea_169": 0,  # T_S100_28 (uncontacted peoples) | task_000013 (geographic comparison)
    "sea_170": 1,  # T_S50_40 (Tom in Great Gatsby) | task_000009 (entity via work/clues)
    "sea_171": 0,  # S_S10_12 (Eli Whitney -> Colt State Park is WRONG!) | step_000004 (already establishes answer)
    "sea_172": 0,  # S_S50_60 (asks WHO Dodgers got, i.e. player, not event!) | step_000019
    "sea_173": 2,  # T_S100_39 (who did Forest Whitaker play in Black Panther -> character name in work!) | task_000011
    "sea_174": 0,  # T_S10_21 (St. Petersburg) | task_000001 (person via work)
    "sea_175": 0,  # S_S100_6 (Grinderman & DIIV -> video game) | step_000050 (new installment)
    "sea_176": 0,  # S_S50_60 (Dodgers Pedro Martinez - obs is Red Sox trade, not stalled intermediate person) | step_000006
    "sea_177": 0,  # T_S10_34 (FA Cup draw) | task_000002 (intermediate person)
    "sea_178": 0,  # S_S50_22 (tracheotomy) | step_000020 (component title -> parent work)
    "sea_179": 2,  # T_S50_27 (Siena Saints baseball team -> former name) | task_000009 (entity via clues)
    "sea_180": 0,  # T_S10_5 (industrialist) | task_000003 (component of collaborative work)
    "sea_181": 0,  # T_S50_40 (Tom in Great Gatsby - fictional character, not biographical namesake) | task_000014
    "sea_182": 0,  # S_S50_31 (Deering NH county) | step_000012 (contest defeat)
    "sea_183": 0,  # T_S50_40 (Great Gatsby) | task_000015 (recency comparison)
    "sea_184": 0,  # S_S10_104 (Colorado House reps) | step_000003 (work + component)
    "sea_185": 0,  # S_S50_69 (Dragonheart voice -> Sean Connery already in obs!) | step_000026
    "sea_186": 0,  # T_S10_22 (which 2008 film Andre Benjamin appeared in) | task_000003 (who contributed component)
    "sea_187": 0,  # T_S100_39 (Forest Whitaker Black Panther) | task_000026 (person's relative)
    "sea_188": 0,  # T_S50_27 (Siena Saints) | task_000013 (geographic comparison)
    "sea_189": 2,  # T_S50_40 (who is Tom married to in The Great Gatsby -> character name in work!) | task_000011
    "sea_190": 0,  # T_S50_33 (Tomb of Unknown Soldier) | task_000014 (person name ambiguity)
    "sea_191": 0,  # T_S50_22 (asks for film title, not character name) | task_000011
    "sea_192": 0,  # T_S100_16 (single work, not shared category across works) | task_000024
    "sea_193": 0,  # S_S10_12 (industrialist state park) | step_000005 (ranking searches)
    "sea_194": 0,  # T_S100_29 (Welsh DJ real name - not duration & capacity) | task_000021
    "sea_195": 0,  # T_S100_20 (Michael Jordan 60pt games) | task_000017 (governing authority)
    "sea_196": 0,  # S_S50_106 (Poncha ingredient) | step_000019 (relationship/event)
    "sea_197": 0,  # S_S50_28 (Italian composer 1925 - composer NOT identified!) | step_000011 (creator identified)
    "sea_198": 0,  # T_S100_11 (Monster House) | task_000020 (property ownership)
    "sea_199": 2,  # T_S100_31 (Beauty and the Beast -> voice actor -> M*A*S*H role) | task_000019 (entity via relation -> attribute)
    "sea_200": 0,  # S_S50_60 (Dodgers Pedro Martinez) | step_000022 (exclude one entity)
    "sea_201": 0,  # T_S50_23 (most World Series) | task_000007 (officeholder)
    "sea_202": 0,  # S_S50_60 (Dodgers Pedro Martinez) | step_000025 (original creator vs successor)
    "sea_203": 0,  # S_S50_31 (Deering NH county) | step_000011 (creator identified)
    "sea_204": 0,  # S_S50_2 (Bosnia Croatia Serbia) | step_000022 (exclude one entity)
    "sea_205": 0,  # S_S100_24 (obs ALREADY says coast of Norway!) | step_000053 (unresolved geographic search)
    "sea_206": 0,  # T_S50_40 (Great Gatsby) | task_000005 (biography)
    "sea_207": 0,  # T_S100_29 (Welsh DJ) | task_000026 (person's relative)
    "sea_208": 0,  # S_S50_22 (tracheotomy) | step_000025 (original creator)
    "sea_209": 0,  # S_S100_121 (Vladimir Yaroshenko -> choreographer -> years) | step_000055 (character played)
    "sea_210": 0,  # T_S50_33 (Tomb of Unknown Soldier) | task_000008 (invention)
    "sea_211": 0,  # T_S50_51 (record producer -> label) | task_000008 (invention)
    "sea_212": 0,  # S_S10_104 (Colorado House reps) | step_000005 (ranking)
    "sea_213": 0,  # T_S100_16 (famous spring) | task_000022 (geographic range + ordinal)
    "sea_214": 0,  # S_S50_106 (Poncha) | step_000012 (contest defeat)
    "sea_215": 0,  # S_S100_123 (Vladimir Yaroshenko) | step_000047 (championship year)
    "sea_216": 2,  # T_S50_22 (film adapted from William Goldman novel starring Anthony Hopkins) | task_000009 (entity via clues)
    "sea_217": 0,  # S_S50_2 (Bosnia Croatia Serbia -> Yugoslavia; obs doesn't name Yugoslavia yet) | step_000019
    "sea_218": 0,  # S_S10_45 (Madrugada genre search succeeded, just needs Birds of Satan) | step_000002
    "sea_219": 0,  # S_S50_2 (Bosnia Croatia Serbia - not an origin date question) | step_000024
    "sea_220": 0,  # T_S50_27 (Siena Saints former name - not facility owner/operator) | task_000004
    "sea_221": 0,  # S_S100_89 (Anna Johansson -> obs IS about Anna Johansson & Imperial Ballet!) | step_000051 (irrelevant namesakes)
    "sea_222": 0,  # T_S100_34 (Harry Potter cost) | task_000021 (duration & capacity)
    "sea_223": 0,  # S_S50_31 (Deering NH county) | step_000014 (present-tense ranking)
    "sea_224": 0,  # T_S50_41 (Crowbar band member) | task_000005 (biography)
    "sea_225": 0,  # T_S50_41 (Crowbar band member) | task_000003 (component of work)
    "sea_226": 0,  # S_S10_16 (Chief Zee + Willis McGahee) | step_000005 (ranking)
    "sea_227": 0,  # S_S100_41 (Sweet Baby songwriter) | step_000057 (voice-cast dub)
    "sea_228": 0,  # S_S100_43 (HTGAWM s4 frank) | step_000012 (contest defeat)
    "sea_229": 0,  # T_S10_34 (FA Cup draw) | task_000003 (component of work)
    "sea_230": 1,  # T_S50_40 (Tom in Great Gatsby -> married to) | task_000002
    "sea_231": 2,  # T_S100_31 (Beauty and the Beast -> actor -> M*A*S*H role) | task_000009 (entity via named work + downstream attr)
    "sea_232": 0,  # S_S100_89 (Anna Johansson ballet company) | step_000037 ('other' production)
    "sea_233": 0,  # S_S100_51 (Infinity Watch character creator - NOT resolved in obs!) | step_000021
    "sea_234": 0,  # S_S100_6 (Grinderman & DIIV -> video game) | step_000031 (product models launch dates)
    "sea_235": 1,  # T_S100_20 (how many 60pt games did MJ have - asks count for MJ, not who holds record) | task_000025
    "sea_236": 0,  # T_S50_22 (film adapted from novel) | task_000005 (biography)
    "sea_237": 1,  # T_S10_22 (Andre Benjamin -> 2008 film; asks for film, not another person) | task_000001
    "sea_238": 0,  # T_S100_34 (Harry Potter cost) | task_000024 (shared category)
    "sea_239": 0,  # T_S100_39 (Forest Whitaker Black Panther) | task_000025 (record holder)
    "sea_240": 0,  # S_S50_69 (Dragonheart voice) | step_000022 (exclude one entity)
    "sea_241": 0,  # T_S10_5 (industrialist w/ state park) | task_000001 (person via work -> another person)
    "sea_242": 2,  # S_S100_41 (Sweet Baby songwriter -> obs explicitly says written by Cris Morena!) | step_000021 (matches work & identifies creator)
    "sea_243": 0,  # S_S10_45 (Madrugada & Birds of Satan; obs ONLY has Madrugada, NOT Birds of Satan!) | step_000004 (already resolved -> stop!)
    "sea_244": 0,  # S_S100_41 (Sweet Baby songwriter) | step_000031 (product models launch dates)
    "sea_245": 0,  # S_S50_66 (Dragonheart voice) | step_000025 (original creator vs successor)
    "sea_246": 0,  # S_S100_121 (Vladimir Yaroshenko -> choreographer -> years; obs doesn't have years) | step_000056
    "sea_247": 0,  # S_S10_45 (Madrugada & Birds of Satan; not resolved & not work title) | step_000001
    "sea_248": 0,  # T_S50_51 (record producer -> label) | task_000005 (biography)
    "sea_249": 0,  # S_S50_2 (Bosnia Croatia Serbia - not a date question) | step_000017
}

assert len(LABELS) == len(blind_idx), f"Mismatch: {len(LABELS)} vs {len(blind_idx)}"
assert set(LABELS.keys()) == set(blind_idx.keys()), "Key mismatch!"

# Map back to (query_id, exp_id)
pair_labels = {}
for bid, score in LABELS.items():
    meta = blind_idx[bid]
    pair_labels[f"{meta['query_id']}||{meta['exp_id']}"] = {
        "blind_id": bid,
        "domain": meta["domain"],
        "pool": meta["pool"],
        "query_id": meta["query_id"],
        "exp_id": meta["exp_id"],
        "label": score,
    }

(BASE / "exp010_blind_labels.json").write_text(
    json.dumps(pair_labels, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
from collections import Counter
print("Saved exp010_blind_labels.json. Total pairs:", len(pair_labels))
for dom in ["webshop", "alfworld", "search_qa"]:
    for pool in ["task", "step"]:
        sub = [v["label"] for v in pair_labels.values() if v["domain"] == dom and v["pool"] == pool]
        print(f"  {dom}/{pool}: n={len(sub)}, dist={dict(Counter(sub))}")
