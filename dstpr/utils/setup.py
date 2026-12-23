# Copyright 2026 Stephen Meisenbacher
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import sys
from sentence_transformers import SentenceTransformer, CrossEncoder
from wtpsplit import SaT

def setup_resources(force_redownload: bool = False):
    print("=========================================")
    print("   Initializing Pipeline Resources       ")
    print("=========================================\n")

    print("Loading Segment-Any-Text (SaT) lightweight model: 'sat-3l-sm'...")
    try:
        SaT("sat-3l-sm")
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

    print("\n=========================================")
    print("Environment setup complete! Ready for action.")
    print("=========================================")