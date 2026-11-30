"""Upload the model and its model card to the Hugging Face.

Sign in once with `hf auth login` first. The token stays on this computer and is
never written in the code. The Space is not uploaded: Gradio Spaces now need a
paid PRO account, so the app in space/ is ready but not deployed (see README).
"""

from huggingface_hub import HfApi

MODEL_REPO = "heli2062/lakeshore-ticket-sorter"


def main() -> None:
    api = HfApi()
    api.create_repo(MODEL_REPO, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(
        repo_id=MODEL_REPO,
        repo_type="model",
        folder_path="model",
        commit_message="Upload the fine-tuned model and its model card",
    )
    print("model:", f"https://huggingface.co/{MODEL_REPO}")


if __name__ == "__main__":
    main()
