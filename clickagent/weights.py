"""Download the click policy from Hugging Face (cached after the first run)."""
REPO, FILE = "tanaysingh1/click-policy-v5", "click_policy_v5.pt"


def default_checkpoint():
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, FILE)
