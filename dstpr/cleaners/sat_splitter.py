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

import torch
from wtpsplit import SaT
from dstpr.profiles import DomainProfile
from dstpr.cleaners.pre_process import filter_clean_sentences

class BatchedSaTSplitter:
    def __init__(self, model_name: str = "sat-3l-sm", device: str = "cuda"):
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.sat = SaT(model_name)
        if self.device == "cuda":
            self.sat.half().to("cuda")

    def split_two_pass(
        self,
        cleaned_docs: list[str],
        profile: DomainProfile,
        batch_size: int = 256,
        min_length: int = 15,
        threshold: float = 0.5
    ) -> list[list[str]]:
        """
        Executes a high-throughput 2-pass SaT sentence segmentation.
        Pass 1: Segments documents into primary sentences.
        Pass 2: Re-segments any compound/long sentences in a single batched pass.
        """
        if not cleaned_docs:
            return []

        doc_sentences_raw = self.sat.split(
            cleaned_docs,
            batch_size=batch_size,
            threshold=threshold,
            outer_batch_size=batch_size * 2,
            verbose=False
        )

        doc_sentence_groups = []
        pass2_candidates = []
        pass2_mapping = []

        for d_idx, raw_sents in enumerate(doc_sentences_raw):
            filtered = filter_clean_sentences(raw_sents, profile, min_length=min_length)
            doc_sentence_groups.append(filtered)
            
            for s_idx, sent in enumerate(filtered):
                if len(sent) > 60:
                    pass2_candidates.append(sent)
                    pass2_mapping.append((d_idx, s_idx))

        if not pass2_candidates:
            return doc_sentence_groups

        pass2_results = self.sat.split(
            pass2_candidates,
            batch_size=batch_size,
            threshold=threshold,
            outer_batch_size=batch_size * 2,
            verbose=False
        )

        replacement_map = {}
        for (d_idx, s_idx), refined_sents in zip(pass2_mapping, pass2_results):
            valid_refined = filter_clean_sentences(refined_sents, profile, min_length=min_length)
            if len(valid_refined) > 1:
                replacement_map[(d_idx, s_idx)] = valid_refined

        final_docs = []
        for d_idx, sents in enumerate(doc_sentence_groups):
            doc_refined = []
            for s_idx, sent in enumerate(sents):
                key = (d_idx, s_idx)
                if key in replacement_map:
                    doc_refined.extend(replacement_map[key])
                else:
                    doc_refined.append(sent)
            final_docs.append(doc_refined)

        return final_docs