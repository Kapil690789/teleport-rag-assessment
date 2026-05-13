from pymongo import MongoClient
import os
from dotenv import load_dotenv

load_dotenv()

uri = os.getenv("MONGODB_URI")
db_name = os.getenv("MONGODB_DB", "teleport_rag")
coll_name = os.getenv("MONGODB_COLLECTION", "documents")

client = MongoClient(uri)
db = client[db_name]
coll = db[coll_name]

print(f"Checking {db_name}.{coll_name}...")
count = coll.count_documents({})
print(f"Total documents: {count}")

if count > 0:
    doc = coll.find_one()
    print("Sample document:")
    print(f"  Chunk ID: {doc.get('chunk_id')}")
    print(f"  Text preview: {doc.get('text')[:50]}...")
    print(f"  Has embedding: {'embedding' in doc}")
else:
    print("No documents found!")
