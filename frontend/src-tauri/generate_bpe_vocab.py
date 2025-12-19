"""
Generate bpe.vocab from bpe.model for sherpa-onnx

sherpa-onnx uses a simple text-based BPE vocabulary file (.vocab),
not the binary SentencePiece model (.model).
"""

import sentencepiece as spm

# Load the SentencePiece model
model_file = r"C:\Users\OS\AppData\Roaming\com.meetily.ai\models\zipformer\bpe.model"
output_vocab = r"C:\Users\OS\AppData\Roaming\com.meetily.ai\models\zipformer\bpe.vocab"

# Load model
sp = spm.SentencePieceProcessor(model_file=model_file)

# Write vocabulary to text file (format: token score)
with open(output_vocab, 'w', encoding='utf-8') as f:
    for i in range(sp.get_piece_size()):
        piece = sp.id_to_piece(i)
        score = sp.get_score(i)
        f.write(f"{piece} {score}\n")

print(f"✅ Generated {output_vocab}")
print(f"Vocabulary size: {sp.get_piece_size()}")
