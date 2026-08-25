# Admin API - Vossamål Dictionary

## Web Interface (Recommended)

The easiest way to edit the dictionary is through the web interface:

1. Start the API server
2. Open your browser and go to: **http://localhost:8000/admin**
3. Log in with your admin API key (from `.env`)
4. Browse, search, edit, create, and delete entries with a user-friendly interface

## Setup

1. Set your admin API key in `.env`:
   ```
   ADMIN_API_KEY=vossamaal-admin-2026-secret-key
   ```

2. Restart the API server after changing the key.

## Command Line API (Advanced)

All admin endpoints require an `X-API-Key` header with your admin API key:

```bash
-H "X-API-Key: vossamaal-admin-2026-secret-key"
```

## Endpoints

### List all entries (paginated)

```bash
curl http://localhost:8000/admin/entries?skip=0&limit=10 \
  -H "X-API-Key: your-secret-admin-key-here"
```

### Get a specific entry

```bash
curl http://localhost:8000/admin/entries/addlu \
  -H "X-API-Key: your-secret-admin-key-here"
```

### Update an entry

```bash
curl -X PUT http://localhost:8000/admin/entries/addlu \
  -H "X-API-Key: your-secret-admin-key-here" \
  -H "Content-Type: application/json" \
  -d '{
    "word": "addlu",
    "pos": "adj",
    "definition": "slutt på, ende på. Forbetring av definisjon.",
    "notes": null,
    "examples": ["dagjen e addlu", "det e addlu"]
  }'
```

### Create a new entry

```bash
curl -X POST http://localhost:8000/admin/entries \
  -H "X-API-Key: your-secret-admin-key-here" \
  -H "Content-Type: application/json" \
  -d '{
    "word": "nyttord",
    "pos": "n",
    "definition": "eit nytt ord i ordboka",
    "notes": null,
    "examples": ["Dette er eit nyttord"]
  }'
```

### Delete an entry

```bash
curl -X DELETE http://localhost:8000/admin/entries/nyttord \
  -H "X-API-Key: your-secret-admin-key-here"
```

## Notes

- After each edit, the dictionary automatically reloads all data structures
- Changes are immediately reflected in search and chat responses
- All edits are saved to `vossamaal.jsonl`
- Remember to regenerate embeddings (`python embed.py`) after making changes if you want semantic search to reflect the updates
