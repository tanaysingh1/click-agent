"""Constants shared by data, model, simulator and demo."""

VLM_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
IMG_W, IMG_H = 1024, 576  # ShowUI-pi's input size: 16:9 kept (v0 squashed to 512x512)
PIXEL_SHUFFLE = 4          # merge 4x4 neighbouring patches into one token (SmolVLM2's pretrained setting)
N_IMG_TOKENS = (IMG_W // 16 // PIXEL_SHUFFLE) * (IMG_H // 16 // PIXEL_SHUFFLE)  # 16 x 9 = 144 (v0: 8 x 8 = 64)
MAX_TEXT = 32           # instruction tokens (padded). v0-v3 used 16; padding is masked, so old checkpoints are unaffected
HZ = 30                 # control rate: one action per frame
CHUNK = 20              # actions predicted per frame (only the first is executed)
ACT_DIM = 4             # v2: [x, y, button, done] with x, y ABSOLUTE in -1..1   (v0/v1: [dx, dy, ...] deltas)
STATE_DIM = 3           # [button, x, y], x, y in 0..1; grounding examples use [0, -1, -1] = "cursor unknown"
ACTION_SCALE = 25.0     # v0/v1 only: deltas were multiplied by this
POST_FRAMES = 6         # frames recorded after the click, on the success screen (teaches "done")

# v2 training recipe (borrowed from ShowUI-pi's train_showui_pi.sh)
NOISE_STD = 0.3         # flow-matching start noise (their noise_std=0.3); v0/v1 used 1.0
STATE_NOISE_STD = 0.005 # jitter the cursor state in training (~6px). ShowUI-pi used 0.02 on 1920px drag targets;
                        # for our buttons (as small as ~26px) 0.02 would teach ~25px wobble while the button is held
GROUND_EVERY = 5        # 1 grounding example per 4 motion examples (their dex_grounding_ratio=4)
T_BETA_MOTION = (1.5, 1.0)     # noise-level sampling for motion (theirs and pi0's)
T_BETA_GROUNDING = (0.5, 1.5)  # grounding leans to nearly-clean inputs: precise final coordinates

SCREENS = ("base", "submit", "delete")  # screenshot index 0/1/2 within a page

PHRASES = {
    ("submit", "generic"): ["submit", "click submit", "press the submit button", "submit the form",
                            "click the submit button", "hit submit"],
    ("submit", "text"): ['click "Submit"'],
    ("submit", "icon"): ["click the arrow", "click the arrow button"],
    ("delete", "generic"): ["delete", "click delete", "press the delete button", "delete this",
                            "delete it", "click the delete button"],
    ("delete", "text"): ['click "Delete"'],
    ("delete", "icon"): ["click the trash can", "click the trash icon", "click the bin"],
}
PHRASE_LIST = [p for v in PHRASES.values() for p in v]


def allowed_phrases(concept, style):
    """Phrase ids valid for a target drawn in `style`: generic ones plus ones that match its look."""
    ok = PHRASES[(concept, "generic")] + PHRASES[(concept, style)]
    return [PHRASE_LIST.index(p) for p in ok]
