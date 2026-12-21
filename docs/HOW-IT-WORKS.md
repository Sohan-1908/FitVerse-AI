# How Wearlens works

The detail behind the [README](../README.md): how the avatar is built, how a garment is recognised
and put on it, and how the looks are made. The design history is in [PLAN.md](PLAN.md).

## The avatar (from Avaturn)

An avatar is made on [avaturn.me](https://avaturn.me/) (from selfies,
with an adjustable body) and brought in: the user exports it there as a GLB and upload it on
`/avatar/import` (`POST /api/avatars/import`). FitVerse doesn't call Avaturn: it checks the file
(`backend/app/avatar/avaturn.py`: a glTF 2.0 binary with meshes, 1–2.4 m tall, at most 80 MB) and
keeps it as `data/avatars/<user>/<id>/avaturn.glb`.

"Create my avatar" opens Avaturn in a new tab (with instructions to dress the avatar in a grey hoodie,
blue jeans and white sneakers, the default outfit); back in FitVerse the user picks the GLB Avaturn
downloaded (a web page can't read the Downloads folder by itself, so this one tap stays), it uploads
at once, and about a minute later it is the user's avatar (no confirmation step; "Edit avatar" on the
Avatar page uploads a new one).

The avatar FitVerse shows **is the Avaturn model** (`ml/blender/avaturn_avatar.py`, about a minute):
its arms lowered from Avaturn's T-pose (80° by default, `arm_angle_deg`, the shoulders following a
little) and its feet set slightly apart, with its own skeleton, its materials
made non-metallic for our viewer, its outfit split into top, bottom and shoes. Avaturn's export has
skin only where it shows (head, hands, ankles), so a **try-on swaps pieces**: a top replaces the
Avaturn top, trousers the bottom, a dress both, shoes the shoes; the rest of the Avaturn outfit stays
(the try-on's plain look is the user's own Avaturn clothes, not FitVerse basics). The garment is a
MakeHuman asset fitted to a hidden MakeHuman body that has the Mixamo skeleton (MPFB's "mixamo" rig,
the same bone names Avaturn uses); body and garment are then bent and stretched bone by bone onto the
Avaturn skeleton, so the garment sits at the user's proportions, and where it shows skin that body
provides it, coloured from the Avaturn hands. **Shape transfer:** the user's build is measured from
the Avaturn clothes themselves (torso, arms and legs, slice by slice along each bone, against an
uncut copy of the hidden body) and the hidden body and new garment are reshaped to it, so a new
shirt keeps the shoulders, chest and waist the Avaturn outfit showed, and its shoulders are lowered
to slope like the Avaturn top's (no raised shoulders). The spine is stood upright onto Avaturn's
(sheared, not turned, so the chest doesn't tip forward into a hunch), a body with no measurements
gets an athletic build (firmer chest, flatter stomach), the chest's forward shift carries on into
the base of the neck and the collarbones, and around the base of the neck the body (and what it
wears) moves as the body round it does on average, so the neck runs smoothly into the chest with no
shelf where its bones meet. **Joins:** at the neck (when the top is
replaced) Avaturn's own neck is carried on down to under the new collar: a skin of faces from its
cut edge, following the outside of the hidden body (rays cast in from inside the chest, so folds
can't catch it) and going just under the collar wherever the hidden body is fuller than the
collar sits on, ending a step past where the cloth covers it and diving in under the collar from
there; each strip keeps to its own direction round the neck and keeps going down (no folds), and any
point still outside the cloth goes under it. It is textured from Avaturn's skin just above the cut
(easing into a band above it, so the neck's creases don't repeat as rings), with Avaturn's normals
at the join, so there is no seam; Avaturn's points that sit a fraction of a millimetre apart on the
cut (its UV seams) start one strip, not several side by side. Across the cut, round the back, the
neck's distance from its axis is evened out along it, all round (Avaturn's neck flares a little
where its hood sat, and the turn in below caught the light as a ridge or a line), up to the chin
at the front only a little; normals turn with it, and the carried-down skin's are smoothed like
the face's, its colour taken from more of the cut further down (no stripes). The collar is lifted
out sideways only, off skin it lies over (lifted along the neck's cut edge, its corners stood up
in points), and the hidden body's neck under the carried-down skin goes, as far out as that skin
reaches. The neck and
the hidden body are tinted to the face's skin tone (the sides of the neck, clear of the beard and
of the pale band Avaturn's hoodie left; at the back the tint reaches up to the hair, where that
band runs);
under a long sleeve the cuff ends at the wrist, Avaturn's hand is cut cleanly inside it and the
hidden forearm goes; with short sleeves the hidden forearm is joined to Avaturn's hand at the wrist.
**The user's own body, and a little motion (2026-12-09).** The import takes one GLB or two: the
avatar, and optionally the same avatar exported from Avaturn without clothes (in either order;
the dressed one is the file with an `avaturn_look` mesh). The second is kept as
`avaturn_body.glb` and, when present, the hidden body is shaped from it instead of measured
through the clothes: MakeHuman's body is moved point by point onto the user's skin, limb by
limb, the garment carried along with the body under it, and then the user's own skin (with its
UVs) takes the MakeHuman body's place, so the figure is exactly the user's from every side. The
neck, hands and wrists are never cut or pushed in under a collar or cuff; a new top sits about
1.6 cm off the torso and 2.2 cm off the upper arms (close, not skin-tight), and a T-shirt's
shoulders settle onto the user's shoulders right up to the neckline. When the avatar's file has
Avaturn's idle clip (breathing, a slight sway; Avaturn's "Avatar with animation" export), every
model is exported skinned to Avaturn's skeleton, standing as built, with the clip played on top of
that pose as small changes from its first frame (about 8 s, a few millimetres, the head up to 4°);
the viewer loops it (not with reduced motion on). Without a clip the model stands still as before. Without the bare body, a try-on joins a
new top to Avaturn's neck where its clothes end; an outfit whose collar covers the whole neck (a
turtleneck) leaves nowhere to join it, and the user is asked to update the avatar with both files.
The viewer's key light follows the camera, so the back of the clothes is lit like the front.
A collared top (the button-up shirt, the blouse, the polo) gets a standing collar made round the
user's own neck, a stand with the collar turned down over it, its points on the chest: the
garment's own collar, carried onto the user's neck, came out pressed flat.

The hidden body has the lean, muscular build Avaturn's own bodies have, its clothes sitting close
on it: inside the Avaturn top it leaves little room at the chest (1 cm at the sides, under 1 cm in
front) and more where the top hangs clear (about 3 cm at the waist), so the chest is broader than
the waist; front and back are both fitted (the two skeletons put the spine at different depths in
the body), smoothed over height, and from the collarbones to the top's most forward point the
chest's front follows the Avaturn top's (full under the collarbones, not peaking low: that read as
a bust). A new top comes in to about 1.2 cm off the body at the torso and upper arms (smoothed, so
folds and hems move together; clear of the collar and cuffs), ends at the hip, and from the chest
down goes half way to hanging straight (the hollow under the chest is gone, the waist still
shows); a back
neckline scooped deep by the fit is raised towards a man's (aiming at a 2.5 cm dip between the
shoulders, at most 4 cm up; laid on the body and split into triangles, so the skin under it is
tested against the surface that is drawn).
Parts of a garment's normal map outside its texture islands are flat, so no light lines show
along the seams.
**Skin under clothes:** MakeHuman's own masks are not used (their jagged edge poked through collars);
skin a garment covers is removed face by face (covered: most of five rays out of it hit the cloth,
so a seam's gap doesn't count), except a band at openings skin comes out of (collar, cuffs, hems,
not pockets); skin poking through near a collar is tucked under and smoothed, and skin still poking
through far from any opening or crossing the cloth (a groin crease) is removed, as is skin the
top wraps on nearly every side (an armpit), skin within 3 cm of a top's cloth and 7 cm from all its
openings (a muscular chest or armpit bulging through it; not the inside of an arm, outside the
cloth and facing it), and skin turned inside out near the
clothes. Feet inside new shoes are removed whole.
A new top is lengthened over Avaturn's high waistband if needed (its body only: the sleeves keep
their length). Limits: specks can show where Avaturn's low-poly jeans meet a folded hem; the
library's garment is the closest match, not the photographed one (a dress shirt's collar is that
asset's collar).

### Older photo avatars (API only)

Before Avaturn, an avatar was made from three photos (face, front, side): MediaPipe measured the
body (`backend/app/avatar/detect.py`, `measure.py`, `appearance.py`) and headless Blender built a
MakeHuman body to those measurements (`ml/blender/make_avatar.py`, see `ml/README.md`). The app no
longer offers it, but the API (`POST /api/avatars`) and the tests still use it, and an earlier
capture's chest, waist and hip still shape the body of an Avaturn avatar.

## Garment library

The app never shows a shop: the user photographs a garment in the store, and the app matches
the photo to the closest 3D garment it knows and puts that on their avatar. The library
of 3D garments is the file `backend/app/garments/catalogue.json`: 33 CC0 MakeHuman garments (tops,
bottoms, dresses, shoes) with name, colour, pattern, tags, the body types they are offered for and
their author. The API syncs the `garment` table with that file at startup.

Each garment is fitted by MPFB to the MakeHuman base body, the same way the avatar's own clothes are
fitted, and `ml/blender/render_garments.py` exports `model.glb` (the base body as a plain mannequin
wearing it) and a thumbnail into `data/garments/<id>/`. The API renders any missing garments in the
background at startup (about 18 minutes on 4 CPU cores; set `GARMENTS_AUTOBUILD=false` to turn that off),
or you can render them yourself:

```powershell
cd backend; .\.venv\Scripts\python -m app.garments            # only the missing ones
cd backend; .\.venv\Scripts\python -m app.garments --all --full-view   # everything, plus a whole-body check image
```

The garment packs (shirts01, pants01, skirts01, dress01, shoes01) must be installed next to the
MakeHuman system assets; see `ml/README.md`. `GET /api/garments` lists the library for the app's
own use; there is no page for browsing it.

## Try-on: photo → your avatar wearing it

1. **Capture** (`/capture`): the phone's rear camera with a guide box ("fill the box with the whole
   garment"), or "Upload photo". The photo and the box go to `POST /api/tryons`.
2. **Recognise** (`backend/app/tryon/recognise.py`): OpenCV GrabCut, seeded with the guide box, cuts
   the garment out of the shop background. Marqo-FashionSigLIP (Apache-2.0, ONNX on the CPU) compares
   the cut-out with labels such as "a photo of a hoodie"; each label maps to a garment type the 3D
   library has (a hoodie is tried on as a sweater), or to "not supported yet" (jackets, bags, hats).
   k-means in Lab gives the main colour and whether it is plain or patterned.
3. **Match**: among library garments of that type, the one whose cut is described most like the
   photo, preferring garments made for the user's body type.
4. **Dress** (`backend/app/tryon/__init__.py`): Blender rebuilds the user's avatar from its saved
   MakeHuman fit, wearing that garment dyed to the photo's colour plus plain basics for the rest
   (a top needs trousers and shoes; a dress only shoes). MPFB fits the garment to the body.
5. **Show** (`/try-on/:id`): the dressed avatar in the 3D viewer, in a neutral grey studio, with a
   "Close-up" view of the garment's area (shoes open in close-up), the colour as a swatch, and, under
   "Wrong garment?", the other garment types to dress the avatar again as one of those.

Takes about 20 seconds (recognition ~1–3 s once the model is loaded, Blender ~12–15 s; one Blender
build runs at a time). Supported: T-shirts, long-sleeve tees, polos/short-sleeve shirts, long-sleeve
shirts/blouses, sweaters/hoodies, tanks/camis, trousers/jeans, shorts, skirts, dresses, boots, flat
shoes, trainers. For tops, sleeve length is checked separately (long, short, sleeveless), so a
"button-up shirt" with long sleeves gets a long-sleeved shirt. When the photo is plain and the 3D
garment's own texture is printed (stripes, a logo), the print is smoothed away before dyeing (its
buttons are kept). Stripes are printed onto the 3D garment; a print that can't be copied leaves the
main colour. The 3D garment is the closest one in the library, not a copy of the photographed one.

**Your Avaturn outfits as the garments.** An avatar imported from Avaturn with both files (dressed
and without clothes) can be given more exports of the same avatar in Avaturn's other outfits:
`POST /api/avatars/<id>/outfits` (one GLB per file field `files`; no screen for it yet). FitVerse
knows Avaturn's outfits by the number of points in their outfit and shoe meshes
(`backend/app/garments/avaturn_outfits.json`: a white collared shirt and jeans, a hoodie, a graphic
tee, a football kit, cargo trousers, suit trousers, boots, dress shoes, ...) and offers each piece
(`app/garments/wardrobe.py`). A photo of a kind one of them is (a shirt, trousers, trainers) is then
tried on as that piece, ahead of the library's: made by Avaturn on the user's own body, it is worn
as it is (`ml/blender/avaturn_avatar.py`, `wear_pieces`), over the bare body, dyed to the photo's
colour with its own folds and stitching (its texture is shared with the rest of its outfit, so the
piece gets a dyed copy). A belt goes with the bottom it came with, a cap with a sweatshirt is
dropped, and the bare body's underwear takes the bottom's colour where a short top shows a gap.
The looks around such a piece are made of the user's other pieces. Avaturn's tops end at the belt,
which on a shirt looks tucked in: a shirt is worn untucked, its torso below the navel drawn out to
hang 12 cm below the waistband (buttons move whole; whatever of the bottom lies wholly under it, a
belt and its buckle, goes; a flap closes the gap below its last button). "Tuck the top in" on the
try-on page (`POST /api/tryons/<id>/tuck`, for tops from the user's outfits) tucks it into the
trousers instead, and brings low trousers up to the waist (the front of the waistband 14 cm above
the hips joint) so less of the shirt shows, with the belt from the user's shirt-and-jeans outfit
(if they gave it) on trousers that have none. Trousers that ran down into the shoes end 1.5 cm
above the back of the shoe, narrowing to the ankle, the hem resting on the tongue in front. Long-sleeved tops (shirt, long-sleeve tee, sweater) are worn with their sleeves
down to the wrist: a sleeve that ends on the forearm (outfit 10's shirt has them rolled up) loses
its roll and is carried on round the user's own forearm to a cuff. "Roll up the sleeves"
(`POST /api/tryons/<id>/sleeves`) rolls them up instead: a long sleeve is cut below the elbow and a
roll made from its own cloth. Each way is built once and kept (`tryon.glb`, `tryon-tucked.glb`,
`tryon-rolled.glb`, `tryon-tucked-rolled.glb`). The files are the user's likeness: they stay in `data/avatars/<user>/<avatar>/outfits/`.

**Privacy:** the store photo may show other shoppers, so it is deleted as soon as it has been
processed, whatever the outcome. Only the garment cut-out (`garment.webp`) and the dressed avatar
(`tryon.glb`) are kept, in `data/tryons/<user>/<id>/`, and "Delete" removes them.

The recognition model (~0.8 GB) is downloaded once; see `ml/README.md`.

## Complete the look

Under each try-on, the stylist (`backend/app/tryon/stylist.py`, rules only, no model) suggests five
outfits built around the photographed garment: it adds the missing pieces from the 3D library (a
bottom and shoes for a top, a top and shoes for a bottom, shoes for a dress, a top and a bottom for
shoes), each dyed to a wardrobe colour, and ranks every combination by colour harmony (in Lab:
neutrals, close or muted opposite hues, light/dark contrast), plain partners for a print, matching
formality, skin tone (no top that washes out next to the face) and shoe sense. Each look has a
one-line reason.

Right after a try-on is ready, every look is built in the background (about 40 s each, one at a
time), each with a full-body picture of the avatar wearing it (`look-<key>.png`, rendered by
Blender with the model). The pictures run down the right of the 3D view ("Basics", "Look 1–5"): tap
one and the avatar changes at once (`POST /api/tryons/{id}/looks/{n}`). Below, "Style
suggestions" has a tab per piece the stylist adds (Bottoms, Shoes…), each card showing that piece
cropped from the look's picture. A look tapped before it is ready is built then (about 15–25 s).
Accessories (watches, bracelets, rings, chains, belts and more: `backend/app/garments/accessories.json`)
are picked for each look from that catalogue only (`backend/app/ai/accessories.py`); on Avaturn
avatars the jewellery and watches are modelled and worn (`ml/blender/accessories_3d.py`). With the
optional local model (`LOCAL_MODEL`, see `ml/README.md`) Qwen3-VL ranks the looks and accessories
and writes their reasons; without it the rules do.

## Compare & save

"♡ Like this look" on a try-on keeps the look the avatar wears (with its tuck and sleeves). The
Looks tab lists saved looks across visits: wear one again, remove it, or pick two to compare side by
side in 3D (`/api/saved`).
