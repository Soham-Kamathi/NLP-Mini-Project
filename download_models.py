import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline
from langchain_huggingface import HuggingFaceEmbeddings


def _download_summarizer_pipeline(device):
    model_name = "Falconsai/text_summarization"
    for task_name in ("summarization", "text2text-generation"):
        try:
            pipeline(task_name, model=model_name, device=device)
            return task_name
        except KeyError:
            continue

    # Fallback for Transformers builds where seq2seq task aliases are removed.
    AutoTokenizer.from_pretrained(model_name)
    AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return "manual-seq2seq-fallback"

def download_models():
    print("Initiating pre-download of AI models...")
    device = 0 if torch.cuda.is_available() else -1
    embedding_device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("\n1. Downloading Summarization Model (Falconsai/text_summarization)...")
    # This will download and cache the summarizer weights (~240MB)
    task_used = _download_summarizer_pipeline(device)
    print(f"✅ Summarization model downloaded successfully! (task={task_used})")

    print("\n2. Downloading Text Embedding Model (all-MiniLM-L6-v2)...")
    # This will download and cache the embedding weights (~90MB)
    HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": embedding_device},
    )
    print("✅ Embedding model downloaded successfully!")

    print("\n🎉 All models have been downloaded and cached! You can now run the Streamlit app.")

if __name__ == "__main__":
    download_models()
