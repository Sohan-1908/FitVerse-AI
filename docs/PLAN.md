# FitVerse AI — build plan

## Decisions (interview, 2026-12-07)

| Topic | Decision |
|---|---|
| Use | Portfolio now, **commercial later** → avatar pipeline is pluggable; default to commercially safe models, research-only models only behind an optional switch |
| Device | Phone and desktop equally (responsive; HTTPS dev server for phone camera) |
| Garments | Free-licensed 3D assets adapted in Blender to a shared base body |
| Users | Shopper only; catalogue seeded from files |
| Deployment | Local first (RTX 3050 Laptop, 4 GB VRAM) |
| Login | Email + password and Google sign-in |
| Timeline | No deadline; each phase must pass before the next starts |

## Core design choice

All avatars share **one base-body topology**. Each user's avatar is the base body adjusted to
their measurements, face and skin tone. Garments are prepared once for the base body and
automatically deformed to each user's shape — that is what makes one-tap try-on possible.

## Phases

| # | Phase | Pass condition |
|---|---|---|
| 0 ✅ | Setup + avatar feasibility test | App runs, login works, GPU/MediaPipe measured, body proportions + skin tone extracted from a photo |
| 1 ✅ | Guided camera capture → saved avatar | Capture once, log out/in, same avatar loads |
| 2 ✅ | 3D viewer | Avatar renders consistently on laptop and phone |
| 3 ✅ | Garment catalogue (10–20 items) | Every item renders on the base body |
| 4 ✅ | One-tap try-on (photo → match → fit → render) | Photograph a supported shirt → avatar wears it |
| 5 ⏳ | AI stylist (rule/score ranking) | Relevant, selectable, previewable suggestions |
| 6 ⏳ | Compare & save | Saved looks reload on a later visit |
| 7 ⏳ | Privacy, consent, deletion, polish | All privacy items covered |

Photo-to-3D garment reconstruction is a separate research track after Phase 6.

## Avatar pipeline options

- **B — landmarks + MakeHuman body (default, commercially safe):** MediaPipe pose/face landmarks +
  user height → body measurements → a MakeHuman (CC0) body built by MPFB2 in headless Blender,
  fitted to the height and chest/waist/hip girths with MakeHuman's own measurement targets. Skin,
  hair and eye colour come from the photos; the face is a realistic generic MakeHuman face. Falls
  back to our own procedural body when Blender is not installed.
- **A — research reconstruction (optional, non-commercial):** SMPL-X body regression +
  FLAME face fitting. Only for quality comparison; never in a commercial build.

## Progress notes

- **Phase 0 (2026-12-07):** RTX 3050 4 GB, CUDA 12.8 OK (3.5 GB free); MediaPipe heavy pose +
  face models load in ~6 s on CPU. Avatar option B chosen as default.
- **Phase 1 (2026-12-07):** option B implemented. Round-trip test (render a known avatar →
  measure it) recovers chest/waist/hip width within ~1–2 cm and depths within ~1 cm.
  Known limits: blocky mannequin look (no hands/fingers detail), hair is a colour cap,
  face texture resolution depends on the camera; garments will need the shared base topology
  (same ring/segment counts for every avatar), which the generator already guarantees.
- **SAM 3D Body (2026-12-07, removed):** tried as an optional body-shape model. It ran on the RTX
  3050 (~77 s per build) but over-estimated hips under a loose jacket, needed a 5 GB PyTorch env and
  a gated, non-standard licence, and its avatar still looked unfinished. Removed along with its
  weights and environment (about 7.6 GB freed).
- **MakeHuman avatar (2026-12-07):** after user feedback (wanted a MetaPerson-like realistic avatar
  from measurements only), the avatar is now a MakeHuman body: height and weight sliders are picked
  first, then the bust/waist/hip girth targets are solved so a convex-hull "tape measure" on the
  mesh matches the photo measurements (within ~1 cm when the targets stay in range). The arms are
  lowered to a relaxed A-pose with a temporary rig, and the outfit is a CC0 T-shirt with jeans cut
  into shorts, plus trainers. Skin is the closest MakeHuman skin texture, recoloured to the
  measured tone; hair, brows and lashes are recoloured to the hair colour. One GLB of ~1.5 MB with
  WebP textures, built in ~15–25 s on CPU. Known limits: generic face (not the user's), a few
  hairstyles only, no hands/fingers posing, and extreme measurements clamp at MakeHuman's slider
  limits.
- **Avatar look parked (2026-12-07):** the user is still not satisfied with the MakeHuman avatar
  compared with MetaPerson, and asked to move on and come back to it later. Open items to revisit:
  likeness (generic face), body shape from loose clothing, hairstyle choice, and overall polish.
- **Phase 2 — 3D viewer (2026-12-07):** the viewer now shows a loading overlay with progress
  instead of a grey placeholder, an error state with Retry (which refetches past the browser cache),
  and recovers when a phone drops the WebGL context (tab backgrounded, low memory). It renders only
  when something changes (`frameloop="demand"`), caps pixel ratio at 2 and skips the unused shadow
  maps, which saves battery on phones. There is a reset-view button, and one-finger drag rotates
  instead of scrolling the page. On phones the outfit colours fold behind an "Outfit colours"
  button, with larger swatches. Checked in the browser at 375×812 (phone emulation) and desktop:
  model ready about 1.3–1.8 s after page open (1.6 MB GLB, one ~0.4 s parse task), no horizontal
  overflow, rotate, face view, reset, context loss and 404 → Retry all work. Pages are now
  code-split: the login/first load is 85 KB gzipped instead of one 1.5 MB bundle, and the 3D viewer
  chunk (~290 KB gzipped) loads only on avatar pages. Confirmed on the user's real phone over
  `npm run dev:https` on the LAN (2026-12-07): Phase 2 passed.
- **Phase 3 — garment catalogue (2026-12-07):** 20 garments from the five MakeHuman CC0 clothes
  packs (shirts01, pants01, skirts01, dress01, shoes01): 6 tops, 6 bottoms (incl. 2 skirts),
  4 dresses and 4 shoes, at least a top, a bottom and shoes for each body type. 34 candidates were
  rendered and checked by eye; left out: leopard flats (toes show through), the leather tiered mini
  skirt and the flapper dress (dark side panels), a noisy tucked tee, and one CC-BY boot
  (`culturalibre_heroine_boots_4`, catalogue is CC0-only). The list lives in
  `backend/app/garments/catalogue.json` and is synced into a `garment` table at startup.
  `ml/blender/render_garments.py` fits each garment to the base body with MPFB (the same fitting the
  avatar uses, so each garment will fit any user's body in Phase 4), lowers the arms, pushes any skin
  that pokes through tight cloth just under it, and exports a GLB (~0.6–1.5 MB; mannequin body +
  garment) and an EEVEE thumbnail (WebP, ~15–30 KB). Fixed on the way: clothes masks delete the
  hidden feet, so the floor was taken from the ankles and shoes sank up to 41 cm under the floor;
  the floor is now the lowest point of anything worn (also fixed in the avatar builder, whose
  trainers sat ~16 cm low; existing avatars keep that until rebuilt). Pass check: all 20 built by
  Blender without errors, every one loads to "ready" in the app's 3D viewer (checked one by one in
  the browser, ~0.3 s each), and the renders were reviewed by eye. Phone layout checked at 375×812
  (two-column grid, sideways-scrolling filter chips, no overflow). Phase 3 passed.
- **No shop (2026-12-07):** a browsable Shop page was added in Phase 3 without being asked for and
  was removed at the user's request. The product is: photograph a garment in the mall → it appears
  on your saved 3D avatar. The 20 garments stay as the app's internal 3D library that photos are
  matched to; the user never browses them.
- **Phase 4 — one-tap try-on (2026-12-07):** the Capture page (rear camera, guide box, or upload)
  sends the photo to `POST /api/tryons`. GrabCut cuts the garment out using the guide box;
  Marqo-FashionSigLIP (Apache-2.0, ONNX, CPU, chosen over a hand-made classifier) names its type,
  k-means in Lab its colour; the closest library garment of that type is fitted by MPFB onto the
  user's own avatar (its saved MakeHuman fit is reused, so no re-measuring), dyed to the photo's
  colour, with plain basics for the rest; the Try-on page shows it in 3D with "Not right? It's a …"
  chips to correct the type. Store photos are deleted after processing; only the cut-out is kept.
  ~20 s per try-on. Checked: 19/20 library garments recognised on mannequin renders and 20/21 on a
  busy background (a tiered maxi dress reads as a skirt); end to end in the browser with an
  uploaded photo (polo recognised 96%, avatar wearing the henley polo, viewer "ready"); phone
  layout at 375×812 with no overflow; 43 backend tests pass (13 new, with fake model and Blender).
  Fixed on the way: try-on colour came out too dark (shadows averaged in), now the cloth's colour
  in good light. Known limits: prints aren't copied; among garments of one type the match is weak
  (cargo trousers → wool trousers). **Not yet passed:** needs a real garment photographed on the
  phone camera (only stand-in photos and the browser's upload were tested; the browser pane has
  no camera).
- **Phone test 1 (2026-12-07): long-sleeved shirt shown as a short-sleeved henley.** The photo of a
  plain maroon long-sleeved dress shirt was recognised correctly ("button-up shirt", 100%), but the
  library had no long-sleeved shirt, so it fell back to the henley polo. Fixed: three long-sleeve tops
  added from the MakeHuman CC0 system outfits (a button-up shirt, a collared blouse, a long-sleeve
  tee; the builder can now keep just the upper piece of a two-piece outfit); new kinds "shirt" and
  "long-sleeve tee"; sleeve length checked separately for tops; a printed 3D texture (the shirt's
  stripes) is smoothed before dyeing when the photo is plain; the dye now averages only the part of
  the texture the garment uses (the shirt came out at 66% brightness because the atlas also holds
  the outfit's jeans); the try-on title drops the library garment's own colour ("Henley polo", not
  "Grey henley polo"); and collar edges are lifted 8 mm off the skin, which removes the jagged skin
  at the henley's neckline. Checked: the same photo now gives the long-sleeved button-up shirt in
  the photo's exact colour (texture mean 74,24,27 vs photo 74,24,27); 12 library renders recognised
  with the right kind and sleeves; 46 backend tests pass.
- **Phone test 2 (2026-12-07): Phase 4 passed.** The maroon shirt photographed on the phone now
  shows as a long-sleeved button-up shirt on the avatar. Asked for after it: the white viewer
  backdrop made a garment's fit hard to judge. The try-on viewer now picks its backdrop from the
  garment's colour (a dark garment on a pale backdrop in a muted opposite hue, a light one on a
  deep slate; shoes the same from their own colour), and has a "Close-up" view framing the
  garment's area (chest, hips and legs, or feet; shoes open in close-up because they are small in
  the whole-body view). Checked in the browser on desktop and at 375×812.
- **Phase 5 — AI stylist, "Complete the look" (2026-12-07, built; waiting for a phone check).**
  Chosen by the user over a "style check" and over doing both. Under each try-on, three outfits
  built around the photographed garment: the missing pieces (bottom + shoes for a top, top + shoes
  for a bottom, shoes for a dress, top + bottom for shoes) come from the 3D library, each dyed to a
  wardrobe colour. Rule/score ranking in `backend/app/tryon/stylist.py`: colour harmony in Lab
  (neutrals, analogous and muted complementary hues, light/dark contrast between neighbours),
  plain neutral partners for a print, matching formality (each library garment has a level 0–2),
  no top that washes out against the skin, shoes only in their usual colours, and no calf-high
  boots under full-length trousers (they poke through in 3D). The three looks differ in the piece
  next to the garment, and each has a one-line reason ("Cream trousers lift the maroon shirt; tan
  boots keep it smart."). Tapping a look rebuilds the avatar in it (about 15–25 s); each built look
  is kept under a name made from its garments and colours, so switching back is instant and a
  changed look is never shown from an old file. The Stylist tab opens the latest try-on's looks.
  Checked in the browser (desktop and 375×812): looks listed, look 1 and 2 built and worn, back to
  basics in 0.7 s. 64 backend tests pass (18 new).
- **Phone test 3 (2026-12-07): looks shown as pictures, neutral studio.** The user found the
  colour-matched backdrop still made the shirt hard to judge, and wanted the suggestions shown like
  their reference: small pictures of the avatar in each look beside the 3D view, tap one to wear it,
  and suggestion cards by kind (bottoms, shoes). Now: the viewer is a neutral grey studio (radial
  grey, no hue) with a low platform, contact shadow and a front-left key light; every look is built
  in the background right after the try-on, with a full-body picture rendered by Blender
  (orthographic, so the page can crop the trousers or the shoes from it by height); the pictures
  run down the right of the 3D view and the figure is centred in the space beside them; "Style
  suggestions" has Bottoms/Shoes tabs (or Tops/Shoes, …) with each piece cropped from its look's
  picture. Builds are written under temporary names and swapped in, so a model being viewed is
  never half-written. No accessories tab: the library has none. Checked in the browser (desktop
  and 375×812): pictures appear as looks finish, a tap switches instantly. 65 backend tests pass.
- **Cloth draping experiment (2026-12-08).** The user asked about FashionCraft for nicer clothes; it
  is a desktop pattern-CAD app (Rust, alpha) that needs sewing patterns, so Blender's own cloth
  simulation was tried instead (`drape()` in `ml/blender/make_avatar.py`: subdivide, pin the
  waistband or shoulders and lightly hold cloth on the skin and at hems, 18 frames of gravity
  against the body and the garments beneath). Compared plain vs draped on a shirt, polo, T-shirt,
  dress, skirt and sweater: sleeves gained folds and a sweater's waistband stopped showing the
  shorts through, but polo and T-shirt hems crumpled into a ruffle where they rest on trousers and
  trouser hems caught on boots. Kept behind `CLOTH_DRAPE=false` (off) for loose kinds only.
- **Avaturn avatars, step 1 (2026-12-08): import.** The user wants avatars that look like them and
  chose Avaturn, as an uploaded GLB rather than the embedded editor (free; the embedded SDK/API is
  a paid plan, and nothing of Avaturn's runs in our app). Built: `/avatar/import` (instructions,
  file, body type, consent), checks and stores the GLB, approval and switching between saved
  avatars. Checked in the browser with a stand-in GLB. Next: inspect a real Avaturn export and
  dress it in try-ons (MakeHuman garments are fitted to a MakeHuman body, so a matched proxy body
  and a transfer onto the Avaturn mesh are needed). 70 backend tests pass.
- **Avaturn avatars, step 2 (2026-12-08): hybrid avatar.** The user's real Avaturn export has a
  52-bone Mixamo-style skeleton in T-pose, and its skin mesh is only head, neck, hands and feet (the
  body is cut away under its clothes). So the avatar is built in Blender: MakeHuman body at the
  Avaturn height plus Avaturn head and hair, aligned on the head joint, cut on a plane through the
  neck seam, MakeHuman neck tapered to the seam, body skin tinted from the Avaturn neck. Avaturn's
  metallic skin made the face dark in the viewer, so the head and hair are made non-metal. Checked with
  the user's file in the demo account (then deleted): build about 30 s, face lit naturally, try-ons
  wear the head. 72 backend tests pass.
- **Avaturn is the only way to create an avatar (2026-12-08, user's decision).** "Create my avatar"
  and "Update avatar" go to the Avaturn import; the photo capture is no longer linked (code kept).
  The user's own Avaturn avatar is imported and active in their account (body girths from their
  earlier capture). Open point: users with no earlier capture get an average body, because Avaturn's
  export has no body to measure.
- **Avaturn avatar as is, try-ons swap pieces (2026-12-08, user's decision).** The user wanted the
  Avaturn body itself, not a FitVerse body with their face. Avaturn's export is the person dressed,
  with no skin under the clothes, so: the avatar is the Avaturn model (arms lowered, non-metal
  materials); a try-on replaces only the matching Avaturn piece, and a hidden MakeHuman body with
  the Mixamo skeleton, warped bone by bone onto Avaturn's, carries the garment and shows skin where
  needed. Default outfit: Avaturn's grey hoodie, blue jeans, white sneakers (users are told to pick
  them). Create flow: Open Avaturn in a new tab, then one tap picks the downloaded GLB (auto-loading
  from Downloads is impossible in a browser; Avaturn's embedded SDK is paid). Backdrop follows the
  clothes: light behind dark/saturated, slate behind pale, complementary tint. Checked: renders of a
  T-shirt, sweater, shorts and a full look on the user's avatar, and a sweater try-on end to end in
  the app; the user's avatars #16 (active) and #17 (in review) rebuilt. Open: specks where a folded
  hem meets Avaturn's low-poly jeans; phone check by the user.
- **Try-on fit on the Avaturn body (2026-12-08, user's feedback).** The user found a red shirt changed
  their whole build, its neck split from Avaturn's and its wrists torn. Now: arms at 80° with the feet
  slightly apart; the build is measured from the Avaturn clothes and the hidden body and garment are
  reshaped to it; the neck join matches Avaturn's rim in every direction (shape, normals, colour from
  the skin at the cut, which is paler than higher up where the beard shadows it); long sleeves end at
  the wrist with Avaturn's hand cut cleanly inside, and the waistband stretch no longer lengthens the
  sleeves (it had pushed the cuffs 6 cm over the hands). Checked: renders of the shirt, shorts and
  plain avatar, and the shirt try-on end to end in the app (demo account, cleaned up); the user's
  avatars #18 (active) and #17 rebuilt.
- **Try-on body shape, collar and neck back (2026-12-08, user's feedback).** The user found the back of
  the neck still not joined, the collar torn ("pit hole"), and the shirt making the body look hunched
  with a belly, and pointed to Avaturn's own clothes fitting with no tears. Measured with ray-cast
  silhouettes: the shirt sat ~5 cm forward of the hoodie at the chest (the skeletons sit at different
  depths) and 2 cm wider per side. Now the torso keeps the Avaturn top's front and width (side ease
  3 cm, front 1.5 cm, depth scaled with width) and ends at the hip (median hem height). The collar
  holes were MakeHuman's jagged clothes masks and skin pulled over the collar: masks dropped, covered
  skin removed face by face with a multi-ray test, skin near openings tucked and smoothed, poking
  skin far from openings (armpits) and faces crossing the cloth removed. The neck keeps Avaturn's
  neck colour, saturation unchanged, over all of it that shows, so the back matches. Checked: renders
  of the shirt, T-shirt, shorts and plain avatar from all sides and close up, the shirt in the app
  viewer; the user's try-on #9 rebuilt (all four looks). Open: faint light fold marks at the shirt's
  armpits; a slightly uneven shorts waistband under the hoodie hem.
- **Shoulders, neck seam, skin tone, armpits and boots (2026-12-08, user's feedback).** The user
  still saw the collar "pit hole", raised shoulders, a face/neck tone mismatch, the head and body
  necks misaligned at the back, the shirt torn under the armpits and boots torn; their goal is
  Avaturn's own look (its neck skin running into the collar with no seam). Now: shoulders lowered
  to the Avaturn top's slope; Avaturn's neck carried on under the collar in its own skin (profiles
  ray-cast onto the outside of an untucked copy of the hidden body, tucked under any collar layer
  the body pokes through, ends smoothed, short profiles filled from their neighbours), the collar
  lifted where it still cuts in, the body's neck beneath removed; neck and body tinted to the face
  tone; skin the top wraps on nearly every side (armpits) removed; feet inside shoes removed.
  Tried and dropped: walking the surface step by step (caught in the throat fold), pushing each
  skin point under the cloth (shards at the collar edge), following the tucked body (rough). Checked:
  renders of the shirt, T-shirt, look 3 (cargo trousers, boots) and plain avatar from all sides,
  above and close up; the shirt look in the app viewer; tests (72 passed); the user's try-on #9
  rebuilt (all four looks). Open: a faint crease where the skin dips under the shirt collar's front,
  a small skin flap at one collar corner, the shirt's own light fold at one armpit, and the neck
  texture repeating faint horizontal bands on the T-shirt's wide neckline.
- **Upper body like Avaturn's, neck and collarbones, armpits (2026-12-08, user's feedback).** The
  user judged the shoes and lower body done, and asked for the shirt's armpit tears fixed, a better
  neck and collarbone, and an upper body (stomach to shoulders) like an Avaturn athletic reference:
  chest forward, flat stomach, straight back. Now: the spine is sheared upright onto Avaturn's
  instead of turned (the turn tipped the chest into a hunch); with no measurements the body gets an
  athletic build (MakeHuman muscle 0.75, weight 0.4); the chest's forward shift is carried into the
  neck and collarbone bones, and the warp is averaged round the base of the neck (body and clothes
  alike), which removes a 4 cm shelf where the neck met the chest (the bright band under the
  collar); the neck's skin dives under the collar once covered (smoothed round the neck), is pulled
  in where still outside the cloth, keeps each strip to its own direction and going down (no
  folds or fins at the back), steps down from a high cut instead of blending the gap out, and takes
  its texture from a band easing above the cut (no rings); skin within 3 cm of a top and 7 cm from
  its openings goes (the pink specks at the chest and armpits), as does inside-out skin near the
  clothes (a white notch at the T-shirt's armpit). Tried and dropped: deleting neck skin lying on
  the collar (holes in the open V), shearing the neck too, sewing seams (the T-shirt is one piece;
  its armpit edges are the sleeve openings). Checked: renders of the shirt, T-shirt, look 3 and the
  plain avatar from all sides, above, behind and close up at the collar and armpits; tests (72
  passed); the user's try-on #9 rebuilt. Open: the shirt's own pinched fold at the armpit (no skin
  shows), a faint collarbone highlight and a slightly lighter skin patch at one edge of the
  T-shirt's neckline, a kink in the T-shirt's lower back where it meets the jeans.
- **A man's chest, the back, the back of the neck (2026-12-09, user's feedback).** The user found
  the front of the neck good, but the chest looked like a woman's from the side, the upper back
  wasn't right, and the back of the neck wasn't done. Causes: MakeHuman's spine sits near the back
  of the body and Avaturn's mid-depth, so the warped torso sat ~5 cm forward at the chest, and the
  old per-slice correction bent it into an S (a bust in front, the lower back bulging past the
  shoulder blades); the garment followed its body into the hollow under the chest; at the back of
  the neck the skin tint stopped 6 cm above the cut (a pale band below the hair), Avaturn's neck
  flares where its hood sat and the skin carried on below turned in under it (a ridge across the
  neck), several of Avaturn's cut points sit a fraction of a millimetre apart (UV seams) and their
  strips ran down side by side (a light line), and the T-shirt's back neckline came out scooped 8 cm
  deep (the asset's own is 4.5). Now: the torso is fitted to the Avaturn top's front and back,
  smoothed over height across bones, and that shift carries into the neck and shoulders; a top
  hangs straight from the chest down, front and back (`hang_cloth`); the back-of-neck tint reaches
  the hair (`even_neck` back_reach); across the cut, round the back, the neck's radius is evened
  along it and normals turn with it, with the extension's first row taking Avaturn's normals
  (`fair_neck`; Blender 5.3's vertex `normal` reads custom normals back, so surface normals are
  computed from faces, copies of a point welded); strips starting together share one path below
  the cut; a deep-scooped back neckline is raised (`raise_back_neck`, up to 4 cm, laid on the body,
  then triangulated: bent quads split one way in Blender's checks and the other way in the export,
  which let skin through); garment normal maps are flat outside their texture islands (the light
  lines along seams in the app). Tried and dropped: fitting the front alone (the chest came out 3 cm
  past the hoodie), closing seams on the T-shirt (its "gaps" are the sleeve openings), a separate
  late skin tuck under the raised neckline (the triangulation was the real cause). Checked: renders
  of the shirt, T-shirt, look 3 and the plain avatar from the front, side, back, low back and above,
  close-ups and untextured renders of the back of the neck, gap scans under the raised neckline
  (3 mm or more); tests (72 passed); the user's try-on #9 rebuilt and seen in the app's viewer (side
  and back of the neck; the viewer's zoom doesn't reach the shoulder seams). Open: a faint warm spot
  in Avaturn's own texture beside the cut on one side of the neck, and the inside of the T-shirt's
  front collar seen over one shoulder from above.
- **The collar from the right, the whole neck, a lean-bulk build (2026-12-09, user's feedback).**
  The back of the neck was fine; from the right, close up, the shirt's collar looked torn, the neck
  should be smooth all round like the face, and the upper body still wasn't right: Avaturn's own
  avatar is a lean, gym-going build with its clothes sitting close on it, ours looked flat and
  narrow in boxy clothes. Causes: lifting the collar off Avaturn's neck measured it against the
  neck's cut edge, which faces up, so its corners were pushed up into points (the "tear"); the neck
  was evened out round the back only, and the carried-down skin copied one point of the cut all
  the way down (stripes) and shaded each strip apart (a lighter panel at the front); the hidden
  body was fitted 3 cm inside Avaturn's hoodie all round, a chest of about 82 cm inside a hoodie of
  about 99, no wider than the waist; its pecs peaked 2 cm past the hoodie low down with the upper
  chest 3-4 cm behind it (a bust from the side); and the top hung straight from the chest. Now: the
  collar is lifted sideways only, off skin it lies over (`lift_over` level); `fair_neck` works all
  round (a little way up at the front, clear of the chin), smooths the skirt's normals and never
  pulls its lowest rows in; the skirt's colour comes from more of the cut further down, and strips
  starting together share their first row; the torso's room is by height (`TORSO_EASE`: 1 cm at
  the chest's sides, 3 cm at the waist); `chest_from_top` sets the chest's front, collarbones to
  peak, just inside the Avaturn top's (body and clothes together); `hug` brings the top to 1.2 cm
  off the body; `hang_cloth` goes half way. Knock-on fixes: the inside of an arm beside a broader
  chest is no longer taken for covered skin (holes), the body under the carried-down neck goes as
  far out as that skin reaches (a band of chest skin showed in a scoop neckline), and a speck of
  Avaturn's body in front of the stomach, once kept as part of a hand, goes (it showed through
  the closer top). Checked: renders of the shirt, T-shirt, look 3 and the plain avatar from the
  front, side, three-quarter and back, close-ups of the collar and neck, untextured and from both
  back corners; front-profile and width measurements against the Avaturn top; tests (72 passed).
  Open: a small fold at the back of the shirt's armpit (there before this change).
- **The front of the body, natural ease, a little motion (2026-12-09, user's feedback).** The side
  view was right, the front wasn't: the user gave Avaturn's own renders (turtleneck, straight
  jeans, sneakers: clothes neither skin-tight nor loose) and two more exports, their avatar
  without clothes (T-pose) and their avatar with Avaturn's idle animation. Now: the import takes
  the bare body too (`avaturn_body.glb`); the hidden MakeHuman body is moved onto the user's own
  skin limb by limb (`onto_skin`, garments carried by the body right under them) and then
  replaced by it; the user's neck, hands and wrists are kept out of every cut, and tucks under a
  collar or cuff move them at most 4 mm, fading out over 3 cm (a ridge showed round the wrist);
  T-shirt shoulders settle onto the user's shoulders up to the neckline (flaps stood up at the
  neckline's corners); a new top is 1.6 cm off the torso and 2.2 cm off the upper arms. Avaturn's
  idle clip is applied as changes from its first frame onto the standing pose, and the GLB is
  exported skinned and animated; the viewer plays it with an `AnimationMixer`. Fixed on the way:
  helper vertex groups counted as bones when finding a point's main bone (shards at the collar,
  a cuff cut jagged). Checked: renders of the shirt and T-shirt looks and the plain avatar (from
  the animated export) from four sides, close-ups of the collar, back of the neck, both wrists,
  and mid-clip frames; motion measured in the exported file; the clip playing in the app's
  viewer; tests (73 passed). Open: a slight rise at a T-shirt's far shoulder corner; the user
  re-imports both files to get the new body and the motion.
- **Shoe, failed shirt, dark back (2026-12-09, user's feedback on the re-imported avatar).** The
  avatar from the animated export "looks perfect", but a shoe's tongue showed through the front of
  one jeans hem, a shirt try-on failed, and from behind the clothes were too dark to see. Causes:
  Avaturn's own shoe sat 2 mm in front of its jeans hem (a tuck leaves points beside a hem alone);
  the backend still ran the old import, so the body file wasn't kept, and without it the try-on
  joins the new top to Avaturn's neck where its clothes end, which a turtleneck hides entirely;
  the viewer's key light was fixed in front. Now: Avaturn's jeans hem is lifted over its shoes (the
  plain avatar and try-ons); a collar over the whole neck without the body file gives a clear
  message (update the avatar with both files) instead of "Couldn't dress your avatar"; the key
  light follows the camera from the viewer's upper left, and the back fill matches the front.
  Checked: renders of the hems from five sides, the shirt try-on from four sides, front and back
  in the app's viewer; tests (74 passed).
- **A shirt's collar (2026-12-09, user's feedback with Avaturn's own shirt as the reference).** On
  the user's own body the shirt's collar hardly showed. Carrying MakeHuman's shirt onto the user's
  neck moves each point with its own nearest body points; a collar's band and fall lie millimetres
  apart over the neck and the shoulder, so they came out pulled apart and pressed flat (averaging
  the move round the neck didn't save it). Now a collared top (the catalogue's cut says "collar": the
  button-up shirt, the blouse, the polo; the try-on job carries `collar`) gets its collar made round
  the user's own neck after the fitting: a 3 cm stand from where the neck comes out of the shoulders
  (measured on the skin before what the shirt covers is cut away), open at the throat, a fold, and a
  fall over it whose points lie down on the chest; the shirt's own collar above the stand's foot
  goes. It takes a small patch of the shirt's texture (each point's nearest UV gave blotches). A
  crew-neck tee's rim rises about as high as a pressed collar, so the catalogue decides, not the
  mesh. Checked: renders of the shirt try-on from the front, three-quarter, side, back and above,
  the tee (no collar); tests (74 passed).
  The job's `collar` (true or false, for a top or dress) also decides how close the top comes to the
  neck, over the guess from the mesh. A crew-neck band made the same way for T-shirts was tried
  and taken out: it sat low on the chest and left the tee's neckline ragged. Still open, seen by the
  user on the shirt: ragged cloth beside the collar from behind and above, a notch of skin in the
  right cuff, and a dark strip under the back hem. The collar's cut now stops where the new
  collar's fall covers it (on the sloping shoulders it ran on past it). The other two come from
  the bare body under MakeHuman cloth (the strip is its underwear, through the kept jeans' waistband);
  a lift of the cuffs over the wrist and a tuck under the kept jeans changed nothing and were taken
  out.
- **Avaturn's own outfits as the garments (2026-12-09, the user's direction).** The user exported
  their own avatar in 10 Avaturn outfits (kept in their Downloads, never in the repo): 1 leather
  jacket over a white tee, joggers, trainers; 2 kurta (band collar), churidar, sandals; 3 black
  suit, white shirt and tie, dress shoes; 4 black denim jacket over a beige hoodie, black jeans,
  trainers; 5 blue graphic tee over a white long-sleeve, cargo trousers, boots; 6 white hoodie,
  blue jeans, boots; 7 striped football kit, boots; 8 purple print sweatshirt, light jeans,
  slides, cap (no hair); 9 red and black leather racing suit; 10 white collared shirt, blue jeans,
  belt, white trainers. Each is the same body (1.854 m), the same 52-bone skeleton and idle clip,
  with one outfit mesh (split into top and bottom as the avatar's own is) and shoes. A job's
  `avaturn_pieces` ([{"slot", "glb"}], with no MakeHuman garments) now wears the piece from that
  file in place of the avatar's own, as it is: Avaturn made it on this very body, so nothing is
  reshaped. Under it is the user's bare body (the dressed export has no skin where its own outfit
  covered it), losing what the pieces cover but a 1.5 cm band at their openings, and skin still
  poking out further from them; it is pushed in under the bottom and shoes, not the top (tucked
  under a collar, the neck crumpled into folds). A top tucked into its own outfit's bottom is
  tucked into this one; otherwise the bottom goes under it. Checked: outfit 10's shirt and outfit
  5's tee on avatar 19, from four sides and close-ups (neck, back collar, hips, hem, wrists): clean
  but for two millimetre specks on the shirt.
  **In the app (same day):** `POST /api/avatars/<id>/outfits` keeps the exports in the avatar's
  folder (`outfits/<look points>-<shoe points>.glb`); `avaturn_outfits.json` describes the known
  outfits' pieces by those counts (kind, cut, name; jackets, the kurta, the racing suit left out,
  and the churidar, which carries the kurta's skirt); try-ons pick a wardrobe piece of the photo's
  kind before the library, dye it (`dye_piece`: the garment dye on a copy of its shared texture,
  averaged over its own UVs) and build looks from the other pieces. Fixed on the way: outfit 10's
  belt counted as the shirt's (a band outside the jeans, like a hoodie's hem): bands that don't
  touch the top and aren't its colour now go with the bottom; outfit 8's cap came as part of the
  top (removed: pieces above the head joint); suit trousers sit lower than jeans and showed the
  bare body's dark underwear under an untucked shirt: those faces take the bottom's colour.
  Checked on avatar 19: a burgundy shirt try-on and its three looks (cream suit trousers, blue suit
  trousers, grey belted jeans), plus hoodie over belted jeans and tee over other jeans. Open: no
  screen for adding outfits; an outfit not in the file is stored but unused; a gap under a short
  top shows as a flat band of the bottom's colour.
  **Untucked shirts, and a tuck switch (same day, the user's request):** the user saw the
  outfit-10 shirt as tucked in (Avaturn's tops end 3–5 cm below the waistband: at the belt) and
  wants shirts untucked, with an option to tuck. A shirt piece is drawn out below the navel to hang
  12 cm below the waistband (`hang_over`), lifted over the bottom and off the skin; the bottom's
  pieces wholly under it go (belt, buckle, waistband: they poked through where the shirt dipped
  behind its buckle); the panel behind its front opening gets a 1.5 cm flap below the navel (the
  panels part below the last button); torso skin from its hem to the navel goes. The try-on page has
  "Tuck the top in" for tops from the user's outfits; the job's `tucked` overrides the reference's
  own. Tried and dropped: tucking library tops (pushed in, their long tails still hung out; cut at
  the waist, they left gaps and the underwear poked through the jeans' back pockets). Also: the
  failed try-on the user saw came from a backend still running code from before the outfits were
  wired in (it picked the library shirt); restarted. Open: a 2 mm speck of the jeans' fly at the
  lowest button in extreme close-up.
  **Tears, full sleeves and a sleeves switch (same day, the user's request):** the user saw tears
  on the untucked shirt: a jagged shard at the tip of its open V, a band just above the back hem,
  ragged rolled cuffs; and wants long sleeves full length by default with an option to roll them
  up. The shard wasn't skin poking through: with the chest skin under the shirt deleted, the camera
  looked past the kept skin's jagged edge into the shirt's dark inside. The skin in the V (below
  the neck joint, at the front) is now kept and pushed just behind the shirt's front panels
  (`in_v`, `behind_front`; deleting it, smoothing it or pushing it under alone each left the
  shard). The band: the part of the shirt lifted over the jeans stood out from the part above;
  the hung part now hangs straight (`hang_straight`: round the body, never narrower going down).
  Sleeves (`sleeves_as`): "full" lets a sleeve that ends on the forearm down to 93% of the way from
  elbow to wrist (rings round the user's own forearm at the sleeve's ease, a turned-in cuff; weights
  from the skin under them; colours sampled from the sleeve above, mirrored, after alternating
  texels showed bands); "rolled" cuts a long sleeve straight across (bisected: cut by its far-apart
  vertices it left a flap) below the elbow, drops its cuff piece, and rolls it from its own cloth
  (a printed sweatshirt's print carries on round the roll), with the forearm under it 4 mm slimmer
  (skin specks showed over the roll). A cuff piece of its own (a hoodie's) is told from a roll by
  reaching past the sleeve. Checked: outfit 10's shirt full and rolled, the hoodie and sweatshirt
  rolled, from all sides and close up. Open: a faint step where the let-down sleeve joins the
  shirt's own; the roll is a little faceted.
  **Tucked tears (same day, the user's screenshots):** the tucked versions, never checked, showed:
  chest skin through the shirt in patches; ragged waistbands (the bare body's underwear, in the
  bottom's colour, standing above a lower waistband in zigzags in front of the shirt pushed in
  behind it); a dark slit down the let-down cuff. Fixes: the V keeps only skin seen through it with
  no cloth just behind (`seen_in_v`: poking skin had counted as seen); every top is lifted off the
  skin, not only a hung one; tucked, the torso skin from just under the waistband (`waistband`:
  its opening's lowest point) to the navel goes, a top ending above the waistband is drawn down
  6 cm below it, and it goes 4 mm inside the bottom below the waistband, easing in over 3 cm
  (`tuck_into`; make_avatar's tuck_body reaches 2.5 cm only); a let-down sleeve's strips take
  their colours from inside the sleeve face they carry on (sampled further up, they crossed the
  texture's seams: the slit was a face spanning the texture; mirrored, a herringbone). Kept neck
  skin poking through a collar's back is pushed under (`push_kept_pokes`). Checked: tucked and
  untucked, with the user's jeans and with suit trousers, at several animation frames.

  **Waist and hems (next day, the user's screenshot):** tucked, about two more buttons of the shirt
  should go in, and the legs (no skin showing at all) should show a little ankle or end exactly at
  the shoe. Tucked, the bottom's waist comes up (`raise_waist`) until its band's top is 14 cm above
  the hips joint at the front, 1.5 cm more at the back: each way round as far as that way needs
  (raised alike all round, suit trousers' dipped front stayed a V), the crotch only 15 % of it (raised
  with the waist, it bared the inner thighs) and the rise stretched above it, the pelvis kept as far
  off the body as before; buttons and loops move whole. The band's top edge (`band_top`) is sampled
  along the open edges every 5 mm, the highest per direction with at most 2.5 cm of the bottom over
  it (pocket openings have the whole band over them; the overlapping ends of a suit's band do not).
  The shirt goes 1 cm inside the bottom's outer layer, along lines from the hips' axis
  (`tuck_into`; by the nearest surface it stayed out in front of the overlap; the first layer, the
  pocket bags, drew it in so far its slope showed through), up to 3 cm over the band's top (a face
  from a row inside to one standing out crossed the edge in teeth), and is cut level 1.5 cm under the
  band's lowest top (`cut_tails`; by whole vertices, its rows 3 cm apart, the hem jumped above the
  band and left a gap seen through). Legs running into the shoes (`hem_above_shoes`) end 1.5 cm
  above them: their last 7 cm made a plain tube (`straighten`: suit trousers break in folds over the
  shoe), the leg cut 3.5 cm above the hem and carried on straight down to it, its texture the leg's
  above, mirrored, and a hem turned in 1 cm. Skin up the leg and just under the hem is drawn inside
  (`ankles_in`: it poked through in patches and notches), and the leg's skin ends level 1 cm under
  the shoe's lowest collar point (`ankles_level`; by the foot's bones, it stood out in jagged bits).
  A belt (the outfit top's band, joined to the bottom) is marked (`fv_belt`): the tuck and the band's
  edge go by the trousers under it, it and the belt loops follow the trousers under them as the
  waist comes up (moved each on its own, a loop stood up and the band poked through the belt), and
  the band is drawn in under it (`under_belt`). Avaturn's belt is separate strap pieces with small
  gaps at the back, which show the trousers behind (dyed alike, barely).
  Hems, again (the user: "the legs are not done correctly"): the shoe's top is its collar behind the
  ankle, not the tongue (4 to 6 cm of ankle showed), the front rests on the tongue, and the leg
  narrows over its last 20 cm to 2 cm round the ankle (it was as wide as the shin, boxy, its inside
  seen). The leg's outline is taken where its edges cross a height (a low-poly jeans' leg had 8
  points near one: the tube was never made).
  Tears, after (the user's screenshots): the skin between the legs, the crotch raised off it, stood
  out of the trousers in a spike (as underwear, in their colour): it goes. The hem's turn-in shared
  its fold with the leg, the normals there averaged to pointing down, and the app's viewer shaded a
  dark band round every hem: the fold is a hard edge, the turn-in facing in.
  Leg length (the user: full-length camo cargo trousers came out three-quarter; "differentiate
  better whether it is a full length pant or a short or a 3/4th pant", as shoppers' photos will
  be): the recogniser measures the cut-out's legs against its rise (background seen between the
  legs taken out first) and says full, three-quarter or shorts (the fashion model alone took a
  mid-calf crop for full length; it decides only where the legs can't be measured), and trousers
  that are shorts, or shorts that are long, change kind. The length goes to the build with the
  Avaturn bottom worn as the photo's: legs too short are cut above their own hem and carried on as
  a plain tube, row by row, to the ankle and the shoe (its texture the leg's band above the cut,
  drawn out down it: weave as soft creases); too long, cut level at mid-calf or above the knee, the
  leg's own ring turned in (not the cut pockets'). The cargo outfit's catalogue entry says
  three-quarter (Avaturn made it so). Also: its "belt" was the long-sleeve's hem under the tee (a
  belt must now have a buckle; other loose bands at the waist go, those in the trousers' colour
  with the trousers), and the jeans' back pockets, part of Avaturn's top, stayed on the cargo.
  The cargo's print, cut and cuffs (the user: "not the same cargo pant... the pattern, style, the
  threads at the bottom of the pants make get tight at ankles"): camouflage is shades of one
  colour and passed for plain by hue (and the background between the legs counted as cloth): the
  colours are read off the cloth alone, and the model says whether it is a print (PRINTS). A
  printed photo gets a swatch: patches of the garment quilted into a seamless square
  (recognise.swatch, saved as print.png with its size in metres), printed onto the Avaturn piece by
  where each bit of it is (print_piece: front and back from the front, sides from the side,
  blended by the smooth normal; the piece's own light and shade held to what folds make). The
  lengthened legs get texels of their own in a widened copy of the piece's texture (_OwnAtlas),
  so the print isn't drawn out down them. Gathered ankles (a drawstring's: the legs narrow at the
  hem in the photo, and the model says so): the leg is hemmed over the shoe in the carried-on cloth
  and drawn in round the ankle in soft folds, bunched above, off the shoe's tongue and heel, a cord
  with a toggle at the outside of each (gather_hems, hem_cords).
  Slides and a layered tee (the user: feet "not clearly visible" in slippers; the ash tee's sleeve
  ends "torn"): open shoes (foot_covered: from the top of the foot, how much has shoe straight
  above it; slides 14%, trainers 100%) keep the whole foot: it isn't cut level at the collar, taken
  out under the shoe or pushed in under the straps (it went in shards, then flat and pale). A top in
  layers keeps them in order after it is lifted off the skin (keep_layers: the long-sleeve under a
  tee's sleeve band, lifted alike, came out through it in patches).
  Arms at ease (the user: held straight, the hands stiff; Avaturn's own editor shows them loose):
  on every frame of the idle, the elbows a little bent forward, the wrists and fingers curled a
  little toward the palm, the thumbs in beside the index fingers (RELAXED, relaxed()).
  Belt loops (the user: "not evenly placed"): Avaturn's were only where its outfit's shirt left
  them in sight, two or three at the front; tucked, they go (and the foot of one sewn to the band
  lies down under the strap), and seven of the trousers' own cloth go evenly round over the belt,
  as on jeans (LOOPS_AT). The strap carries on where the band wasn't found (a gap at a side
  pocket), its depth evened (it wavered, the light streaking along it).
  And then (the user): a hole by the right ankle bone (hide_under and drop_pokes for the shoes and
  trousers spare skin above the shoe's top and below the hem: neither covers it); a belt on every
  pair of trousers tucked (the grey jeans' own belt, joined to them, took their dye and went pale
  grey: dye_piece keeps a belt's own colours, all but its loops; tucked, any own belt, only Avaturn's
  front of one, goes for the full belt the other looks wear); its strap level and round, over the
  band's highs (it stepped with the band's edge and dipped into the back seam); black streaks on the
  rolled cuffs (Avaturn's own roll: at its folds, faces and corners whose normals point against
  them, black in the app from either side; before export, every clothing face is wound with its
  normals and a corner pointing against its face takes the face's normal; a roll made here faces
  out, its folds sharp).
  Next round (the user): a hole at the back of the neck, tucked only (drop_pokes took a speck of
  neck through the collar, and the face above it: above the neck joint's 3 cm below, skin is pushed
  in instead); the belt's slanted ends and metal tip (now cut straight 10 degrees in, at most 45
  from the buckle, the strap one piece all round behind it, its top at the band's, so no pale strip
  of band shows under the shirt); trainers empty inside, their lining seen beside the tongue (the
  ankle skin is cut 3.5 cm under the collar, not 1, what the shoe covers going in hide_under).
  A belt, tucked (the user): trousers without one wear the belt of the user's outfit that has it
  (avaturn_outfits.json "belt": the shirt-and-jeans outfit), moved onto their waistband. Avaturn
  models only its front (an untucked shirt hides the rest): the strap is carried on round the back
  in its leather, under its ends (cut on the slant, they left a notch), upright, as far out as the
  band. That outfit's own belt loops stay behind.
  Checked: jeans and suit trousers, tucked and not, sleeves full and rolled, front, back, sides,
  close-ups and animation frames.
  Track pants (the user: light grey wide-leg track pants with a white side stripe came out
  "shiny or torn", and the looks suggested shirts and rings with them). Why the tearing kept coming
  back: an Avaturn piece carries details painted for its own colour (pocket welts, quilting, knit
  noise, sheen), and dyeing by ratio blew them up on a new colour; bits of other garments sit inside
  a piece (the leather jacket's hem inside the joggers); maps went out of line when a texture was
  widened; and skin was taken out where cloth sits low. Now: the photo's style (sport, casual, smart),
  leg fit (wide, straight, slim), drawstring waist, cord colour and side stripes are read from it
  (recognise: _zero_shot, side_stripes, cord_colour; GrabCut seeded, so a photo reads the same each
  time); a garment is made from a piece of its style (track pants from the joggers, not the suit
  trousers: style_of, choose); dyed cloth is matte, a quilted piece's normal map smoothed, dark
  texture detail damped (DETAIL_FLOOR); other garments' bands in a piece dropped (foreign_bands);
  wide legs let out from the thigh down (let_out_legs); stripes painted down the outside of each leg
  (stripe_piece) and cords hung at the front (waist_cords); an elastic waist worn at the waist
  (ELASTIC_WAIST: left as low as the joggers sit at the back, a slit of skin showed above them), the
  skin above it left as it is, the underwear's pale band recoloured too, and skin the raised seat
  leaves outside cut away (outside_of). Looks around a sporty garment are sporty (suits: pieces
  wrong for the style left out where any fit it) and finished with accessories of the style
  (EXTRAS: a sports watch, a cap, a gym bag...; said, not worn).
  Then, looking closer: the joggers' knees stood out of the legs let out (now round the straight
  line hip to ankle, round from the knee down, and finer first: Avaturn's joggers are a dozen
  points round a leg, their facets showed once round); the jogger's cuff, a panel of its own, stood
  in a band at each hem (a loose leg is cut above it and drawn out to the hem, LOOSE_KEEP, its
  normals the new shape's: smooth_corners); white flecks and a glow along the seams (other garments
  in the atlas, dyed near white, were blurred into the piece: only its own texels are dyed and
  blurred, uv_cover); a layered tee's long-sleeve came out pink under a burgundy tee, its chest
  graphic a pink blob (each piece of a mesh is dyed against its own shade, a print taken out
  first); the stripe's edges in teeth (blended over a texel); a belt on track pants tucked (none on
  an elastic waist).
  Checked: track pants and the black joggers, every look, tucked and not, front, back, sides,
  close-ups at the waist, crotch, knees and hems; the cargo and the shirt with cream trousers.
- **Phase 6 — Compare & save (2026-12-10, built; waiting for the user's check).** "♡ Save this look"
  on a try-on keeps what the avatar wears now: the look, tucked or not, sleeves rolled or not
  (`SavedLook`, `POST /api/saved`; saving the same thing twice keeps one). The Looks tab lists them
  with their picture, pieces, extras and date; "Wear it" puts the look back on its try-on
  (`POST /api/saved/{id}/wear`); a look whose model was rebuilt away is "Dress again"
  (`/redress`, built from the saved garments). Picking two shows them side by side in 3D (stacked
  on a phone). Deleting a try-on takes its saved looks. Checked in the browser with the local test
  account: save two, see them listed, compare, wear again, phone layout.
- **Phase 7 — Privacy, consent, deletion (2026-12-10, built; waiting for the user's check).** "Your
  data" (the name in the top bar; "Your data" on a phone): counts of avatars, try-ons, saved looks
  and stored MB; what is kept and why; the consents given (each kind once, with how many times and
  the last date); "Download my data" (`GET /api/account/export`: a zip of the account, consents,
  avatars, try-ons and saved looks as JSON, the avatar and Avaturn files, each try-on's garment
  cut-out and model, the saved looks' models and pictures; no password hash); "Delete my account"
  (type DELETE: removes every file folder of the user and the database rows, logs out; refused while
  something is still being built). Already in place from earlier phases: consent before storing an
  avatar, store photos deleted after the garment is cut out, deleting an avatar or a try-on.
  Tests: `tests/test_saved.py` (5).
- **Testing round 1: navy T-shirt (2026-12-10).** Read right (t-shirt, 99%), but the user's only
  crew-neck short-sleeved Avaturn top is a tee layered over a long-sleeved top: dyed navy, its
  cream under-layer became long navy sleeves (and a pale band below the hem, at the waist). Worn as
  a plain tee (`layers: "outer"`, any Avaturn top tagged layered), `drop_under_layer` removes the
  pieces in the colour of those reaching down the forearms (near the forearm: hanging down, the
  arms' axis also passed the tee's own hem). Torn ankles above jogger cuffs: inside closed shoes
  the foot's skin went vertex by vertex, ending in jagged bits with the shoe's lining between them;
  now it is always cut level 3.5 cm under the collar (`ankles_level`). With sandals, a face of the
  ankle under the cuff went as "poking" out of the joggers (a dark hole): skin below a bottom's legs
  is spared (`below_legs`). Stylist: the same joggers came in all three looks (and "denim blue"
  joggers, black shoes twice): each added piece is now a different garment and the shoes a
  different colour in each look; only denim takes "denim blue" and denim only jeans' colours;
  sandals never in smart looks. Accessories: three a look, one from each group (casual: a chain, a
  bracelet or watch, a ring or sunglasses, a bag or beanie; smart: a watch or bracelet, a ring, a
  belt/pocket square/briefcase; sporty: no jewellery). Tests: 104.
- **Testing round 2 (2026-12-11).** The new T-shirt try-on got the number of a deleted track-pants
  try-on (SQLite reuses the newest row's id) and so the same `model.glb?v=2` URL, which the browser
  keeps a day: the new try-on showed the deleted one (a white tee and ash track pants; "delete
  doesn't work"). File URLs now carry the row's version and creation time (`stamp`); a test deletes
  and re-adds a try-on. Behind, low joggers' back waistband sat under a tee's hem, the skin above
  it (coloured as underwear) showing in a jagged band: an elastic waist now also comes up 4 cm more
  at the back (`ELASTIC_BACK`). (Hanging tees over the waistband like shirts was tried: too long,
  notched hem corners, a pinhole.) Tests: 105.
- **Testing round 3 (2026-12-11).** The user wanted tees longer, over the waistband: T-shirts,
  long-sleeve tees, polos and tanks now hang 5 cm below the bottom's top untucked, like shirts
  (`UNTUCKED_HANG`). The specks through the hung tee's back and the notches at its hem were the
  joggers' elastic waist, raised after the tee had been lifted over it: under a top hanging over
  it, the waist isn't raised (the tee covers it; the skin under it goes). Checked on joggers and
  slim jeans, front, back, sides.
  Then: over the user's own low jeans (Basics) the tee didn't move (5 cm below their top was where
  its hem was): an untucked top now hangs at least to halfway down the fly, 6 cm below the hips
  joint (`UNTUCKED_HEM`), whatever it is over.
- **Testing round 4 (2026-12-11): a navy-and-white striped tee.** It came out plain navy with the
  Avaturn tee's own chest graphic. (1) Its white stripes went with the photo's white ground, so the
  print swatch found no whole patch of cloth: it falls back to the cut-out as it is. (2) A piece of
  the user's Avaturn outfits always has its own print smoothed away when dyed (`smoothed`): a
  graphic tee's graphic is never the photo's, and its name drops "graphic" ("T-shirt"). (3) Stripes
  are laid out straight from the photo's averaged repeat (`stripe_swatch`), and two-colour prints
  are enlarged and made crisp (`crisp`). (4) `print_piece` no longer projects from above (it
  smeared stripes on shoulders and chest), blends between swatch pixels, and paints triangles' own
  texels after their margins (ticks along stripe edges). The page says "with its print", or that
  the print couldn't be copied, instead of "prints aren't copied yet".
  Then: Look 3 still showed the old tee: the app and the rebuild bumped the version at once (the
  same number), so the browser kept its copy. Model and picture addresses now carry the file's
  write time too (`written`). And the photo's navy neckband and cuffs: for a striped top,
  `trims` reads the band just inside the neckline and each sleeve's end (≥85% one of its two
  colours), and the build paints the Avaturn tee's own neckband and cuff strips (`trim_bands`) that
  colour instead of printing them.
  Then: the stylist's Look 3 piece (Avaturn 3028's three-quarter cargos) was named "cargo
  trousers": it is "3/4 cargo shorts" now, and the stylist's sentences call any three-quarter
  trousers "3/4 shorts" (`stylist.noun`). Look keys are unchanged (no rebuild).
  Then: the striped tee looked torn at the back over cream joggers: its back hung only to the
  joggers' top (the front, longer, set the stretch). `hang_over` now stretches each of 24
  directions round the hips to its own hem, the side slits (hems far above the rest) left out, so
  it hangs level all round. (Painting the hem band navy as well was tried and dropped: Avaturn's
  front hem piece is 6 cm deep in the middle, a broad navy band; trims are neckband and cuffs.)
  Under 3/4 shorts the outer ankle was dented into a crater of flat facets: skin within 3 cm of
  the trainer's higher heel counted as inside the shoe and was pushed in. It is 1.5 cm now, and
  skin above the shoe's top is kept where it is.
  Viewer: no white platform; tried a dark room (the face came out under-lit, the whole figure
  dull), now a neutral grey studio (#858585, no tint from the clothes: `lib/backdrop` is gone) with
  three-point lighting that rides with the camera: a key in front, a little left and above (the
  face lit), a softer fill from the front right, and a rim behind the avatar. His shadow falls on
  the floor (`GroundShadow`): a light fixed in the room, front left and high, that only casts, onto
  an invisible floor that shows nothing but the shadow; the body receives none. Top bar: line icons drawn inline
  (`NavIcon`), each named in a tooltip on hover or focus; the phone's bottom bar uses them too.
- **Garment analysis, accessories, keeping a look, 12-hour cleanup.** (1) The local vision-language
  model Qwen3-VL-2B (llama.cpp on the GPU, started when needed and stopped after two idle minutes)
  reads the garment's attributes into a fixed form (`ai/garment_attributes.py`): each answer one of
  a list, its confidence the model's own probability for it (renormalised over the allowed values:
  asked to rate itself, it said 0.95 for everything), under 0.5 or contradicting the category
  "unknown". Stored as `details.attributes`, cached; FashionSigLIP's reading is the fallback and
  still drives the try-on. (2) Accessories come from a catalogue of 30 generic items
  (`garments/accessories.json`): scored by style, formality, metal against the garment's colour and
  pattern; the model picks one per category among the top three (its answer constrained to their
  ids) and writes why, a reason that names a colour neither has, another item or a price being
  replaced by one written from the scores (`ai/accessories.py`). The stylist's own "finish it with"
  accessories are catalogue ids too. The API says whether the look on screen shows each. (3) "Keep only this look" (after a confirmation) saves the worn look and
  deletes the try-on's other generated models and pictures (`POST /api/saved/keep`); the others
  are no longer built in advance. (4) A try-on's generated files, cut-out and print expire 12 hours
  after it is made (`expires_at`; `tryon/cleanup.py`, a background sweep every 10 minutes and at
  startup): with no saved look the folder and the row go; a saved look keeps its recipe, cut-out
  and print, its model and picture 12 hours after they were last built (rebuilt on the Looks page).
  Avatars and the garment renders are never touched; a file in use is retried at the next sweep.
  Try-ons made before this got 12 hours from the first start.
- **The AI's accessories on the avatar.** On an Avaturn avatar every look (basics and each stylist
  look) wears the accessories the model picked that FitVerse models: watches, bracelets, rings,
  chains and necklaces (16 of the 28 catalogue items, `asset: "fitverse"` with a
  `model`). They're built in Blender with the look (`ml/blender/accessories_3d.py`, our own
  geometry, no downloads), sized to the body they're put on and each weighted to one bone, so they
  move with the idle clip. A watch on the left wrist and a bracelet on the right: the wrist's
  outline is measured by rays out from inside it (the thigh beside a hanging hand never counts), and
  under a long sleeve they sit just below its cuff, a watch's whole face showing. A ring on the
  right ring finger, sized the same way (18.5 mm across on the user's avatar). A chain or necklace lies on the skin within an open neckline
  (under the collar round the back; shallower than it would hang, so a pendant still shows) or
  over a crew neck, pushed clear of anything it would pass through. The belt is still the one of
  the user's own outfit, with a tucked top. Each model records what it was asked to wear (the
  glTF scene's extras): a look built before, or for other picks, is built again in the background,
  the one on screen first (then shown again). Try-ons made before the AI's analysis get it from
  their kept cut-out first. MakeHuman avatars wear none ("Worn by avatars made on Avaturn").
  Checked on the user's avatar (renders deleted after): try-on 14's four looks rebuilt with the
  model's picks (Qwen3-VL re-read the tee; a leather-strap watch, silver chain bracelet, silver ring
  and aviators, since taken out), and every style rendered close up at two frames of the idle clip.

- **Sunglasses out; a watch face that shows; accessories one at a time; no Stylist tab.** (The
  user.) Sunglasses first: refitted as Avaturn fits its own (measured on an export of the user's
  wearing its aviators: 62 x 52 mm lenses level with the eyes, 15 mm in front of the sockets,
  either side of the nose, arms straight back at the temples), then taken out altogether: they
  changed the face. The three are gone from the catalogue, the AI's picks (prompt version 3) and
  the stylist's finishing touches (a black steel ring keeps casual looks at three rings); a try-on
  that had picked a pair is built again without. A watch's dial showed blank from afar (a disc laid
  0.6 mm over the case's top, hands 0.1 mm over that: the viewer couldn't tell them apart): the dial
  is now the case's own top, with a raised bezel and hands and hour marks standing 0.6 to 1.8 mm
  proud, 12 and 6 where the strap leaves the case, 3 towards the hand, ten past ten. The try-on
  page names the accessories as chips; one tapped there, or on the avatar (its parts are named
  `acc_<id>`), shows what it is, why it was picked and whether the avatar wears it. The Stylist tab
  only opened the latest try-on, whose looks are under the avatar: gone (`/stylist` goes to the
  try-on).
- **The AI chooses what each look pairs with the garment.** (The user: "different pants suggested
  by AI model that matches the cloth".) The stylist's rules still score every outfit, then
  shortlist the piece next to the photographed garment (bottoms for a top; a top for bottoms;
  shoes for a dress): six, each a different colour and, where there is a choice, garment, named as
  worn ("mid-grey slim jeans", not the dyed garment's own "black slim jeans"). Qwen3-VL sees the
  photo and the shortlist and picks three, best first, with a sentence each (`ai/outfits.py`,
  answers held to the shortlist's ids; ~13 s, cached). A pick off the list or repeated is filled
  from the rules' order; a reason naming a colour neither has (a measured very pale colour may be
  called white), another option or a price gives way to the rules' reason. Each look's shoes are
  then the best that differ from the looks before. The choice is kept with the try-on with the
  shortlist's key and made again when that changes (another wardrobe, a new analysis), for older
  try-ons when their looks are next asked for; a kept look is never changed. Without the model, the
  rules' looks as before. The worn look's line carries an "AI pick" tag when the model chose it.
  Checked: try-on 14 (navy striped tee) got mid-grey slim jeans, denim-blue slim jeans and olive
  3/4 cargo shorts, all three reasons the model's; the demo maroon shirt burgundy wool trousers,
  olive wool trousers and mid-grey cargo pants.