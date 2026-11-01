import sys
import spacy
from sentence_transformers import SentenceTransformer, CrossEncoder
from wtpsplit import WtP

def setup_resources(force_redownload: bool = False):
    print("=========================================")
    print("   Initializing Pipeline Resources       ")
    print("=========================================\n")

    print("Loading Segment-Any-Text (SaT) lightweight model: 'sat-3l-sm'...")
    try:
        WtP("sat-3l-sm")
        print("✅ SaT 'sat-3l-sm' model is ready.")
    except Exception as e:
        print(f"❌ Failed downloading SaT model: {e}", file=sys.stderr)

    bi_model_name = "BAAI/bge-small-en-v1.5"
    print(f"Loading Bi-Encoder: '{bi_model_name}'...")
    try:
        # SentenceTransformers checks the local cache folder natively
        SentenceTransformer(bi_model_name)
        print(f"✅ Bi-Encoder '{bi_model_name}' is ready.")
    except Exception as e:
        print(f"❌ Failed downloading Bi-Encoder: {e}", file=sys.stderr)

    print("-" * 40)

    cross_model_name = "BAAI/bge-reranker-base"
    print(f"Loading Cross-Encoder: '{cross_model_name}'...")
    try:
        CrossEncoder(cross_model_name)
        print(f"✅ Cross-Encoder '{cross_model_name}' is ready.")
    except Exception as e:
        print(f"❌ Failed downloading Cross-Encoder: {e}", file=sys.stderr)

    print("-" * 40)

    spacy_model = "en_core_web_sm"
    print(f"Loading spaCy Linguistic Parser: '{spacy_model}'...")
    try:
        if force_redownload:
            raise OSError 
        spacy.load(spacy_model)
        print(f"✅ spaCy model '{spacy_model}' is locally available.")
    except OSError:
        print(f"Model '{spacy_model}' not found or redownload forced. Fetching from mirror...")
        try:
            from spacy.cli import download
            download(spacy_model)
            print(f"✅ spaCy model '{spacy_model}' successfully configured.")
        except Exception as e:
            print(f"❌ Failed downloading spaCy model: {e}", file=sys.stderr)

    print("\n=========================================")
    print("Environment setup complete! Ready for action.")
    print("=========================================")