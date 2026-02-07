from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="Vyvo/echo-ft", 
    repo_type="model", 
    ignore_patterns=["*.md", "*..gitattributes"],
    local_dir="checkpoints",
    token="hf_mHuGvBOCmCyfFXpmRDuZkULgiAyoBckAjpp", # yeni bir token-id yazın.
    )
