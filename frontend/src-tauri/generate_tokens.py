import json
from pathlib import Path

# Read config.json (which contains token mapping)
config_file = Path("d:/viettel/meeting-minutes/meeting-minutes/zipformer-30m-rnnt-6000h/config.json")
output_file = Path("C:/Users/OS/AppData/Roaming/com.meetily.ai/models/zipformer/tokens.txt")

with open(config_file, 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Write as plain text tokens
with open(output_file, 'w', encoding='utf-8') as out:
    for line in lines:
        # Each line is: "▁TOKEN ID"
        # We need to write just: TOKEN
        token_text = line.strip().rsplit(' ', 1)[0]  # Remove ID at end
        out.write(token_text + '\n')

print(f"✅ Generated {output_file}")
