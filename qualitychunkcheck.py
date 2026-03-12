import json

with open('data/processed/chunks.json', encoding='utf-8') as f:
    docs = json.load(f)

print(f"Total chunks: {len(docs)}")

for i in [50, 500, 5000]:
    d = docs[i]
    print('='*50)
    print(f"Source: {d['metadata']['source']}")
    print(f"Chunk {d['metadata']['chunk_index']} of {d['metadata']['total_chunks']}")
    print(f"Text: {d['text'][:400]}")
    print()