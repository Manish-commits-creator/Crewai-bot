import os, uuid
from typing import Dict, List
from crew.config import OUTPUT_DIR

class CodeWriterTool:
    name = "code_writer"
    description = "Write code files to disk. Input: {files:[{path, content}], session_id?}"

    def run(self, files: List[Dict], session_id: str | None = None) -> str:
        sid = session_id or str(uuid.uuid4())[:8]
        base = os.path.join(OUTPUT_DIR, sid)
        os.makedirs(base, exist_ok=True)
        for f in files:
            path = os.path.join(base, f["path"])
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as fp:
                fp.write(f["content"])
        return base  # return folder path
