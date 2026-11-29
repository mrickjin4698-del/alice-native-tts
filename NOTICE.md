# Third-party notices

The Mandarin pronunciation tables, BERT tokenizer data, and pinyin splitting
code in `src/frontend/` are adapted from SmileSky's GPT-SoVITS Rust project:
<https://github.com/mzdk100/GPT-SoVITS>, commit
`39dcc7f8171bd7c909058486c85ccd5580e085a9` (Apache-2.0). The upstream license
text is included in `LICENSE`.

The v2Pro graph interface, English GRU inference, text segmentation, BERT
alignment, reference resampling, and cancellation code were implemented for
Project Alice.

The phoneme ordering in the native pack tool follows the g2p_en checkpoint
format from Kyubyong Park and Jongseok Kim's Apache-2.0 g2p project.
[g2p_en](https://github.com/Kyubyong/g2p)

The weight-free v2Pro and v2ProPlus operator graphs in `src/checkpoint_native/graphs/` are
built from the Apache-2.0 GPT-SoVITS minimal-inference architecture at
`6916eb2e9c227aeb28468ce6fa86ad5b17ead532`. The maintainer script
`tools/generate-v2pro-checkpoint-graphs.py` rebuilds them with PyTorch 2.7 and
ONNX opset 20 using freshly initialized modules. The FP16 templates use ONNX
Runtime's float16 converter on the weight-free graphs. Inference binds
checkpoint tensors to the external inputs in memory. [GPT-SoVITS minimal inference](https://github.com/GPT-SoVITS-Devel/GPT-SoVITS_minimal_inference/tree/6916eb2e9c227aeb28468ce6fa86ad5b17ead532)

Model packs are separate from this source distribution. Each pack must retain
the applicable provenance and license terms for GPT-SoVITS, G2PW, Chinese
RoBERTa, HuBERT, ERes2Net, g2p_en, CMUdict, and any custom voice weights or
reference recordings it contains.

The optional Japanese frontend uses the BSD-3-Clause JPreprocess library.
Its local NAIST-JDIC dictionary is distributed separately. The checkpoint
phoneme adapter uses accent transitions from Open JTalk full-context
labels. [JPreprocess](https://github.com/jpreprocess/jpreprocess) ·
[ESPnet phoneme tokenizer](https://github.com/espnet/espnet/blob/master/espnet2/text/phoneme_tokenizer.py)

## Cantonese pronunciation data

The native Cantonese lexicon is generated from ToJyutping 3.2.0. Alice
uses its phrase readings with the GPT-SoVITS v2 phoneme inventory.
[ToJyutping](https://github.com/CanCLID/ToJyutping)

BSD 2-Clause License

Copyright (c) 2024 Cantonese Computational Linguistics Infrastructure Development Workgroup
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
