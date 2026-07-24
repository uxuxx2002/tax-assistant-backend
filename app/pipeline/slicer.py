"""????? - ?? legal_chunker ?????????"""

import logging
import re
import tempfile
import os as _os
from typing import List, Dict

from .legal_chunker import parse_legal_document, _cn_to_int

logger = logging.getLogger(__name__)


class DocumentSlicer:
    """?????????

    ?? legal_chunker ? parse_legal_document ?????????
    ???????????????????????
    """

    def slice_document(self, text: str, source: str, title: str = "") -> List[Dict]:
        """?????

        1. ??????????parse_legal_document ???????
        2. ??????
        3. ??????????????
        4. ???????????????????
        """
        tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8')
        tmp.write(text)
        tmp_path = tmp.name
        tmp.close()

        try:
            doc, _ = parse_legal_document(tmp_path)
        finally:
            _os.unlink(tmp_path)

        chunks = []

        if doc["articles"]:
            ch_titles = {c["number"]: c["title"] for c in doc["chapters"]}
            sec_titles = {(s["chapter"], s["number"]): s["title"] for s in doc["sections"]
                          if s["chapter"] is not None}

            for art in doc["articles"]:
                metadata = {
                    "source": source,
                    "title": title,
                    "article": "?{}?".format(art["number"]),
                    "article_number": art["number"],
                    "chapter": art["chapter"] if art["chapter"] is not None else 0,
                    "section": art["section"] if art["section"] is not None else 0,
                    "chunk_index": len(chunks),
                    "total_chunks": len(doc["articles"]),
                }

                buf = []
                if art["chapter"]:
                    ct = ch_titles.get(art["chapter"], "")
                    if ct:
                        buf.append("??{}? {}?".format(art["chapter"], ct))
                if art["section"]:
                    key = (art["chapter"], art["section"])
                    st = sec_titles.get(key, "")
                    if st:
                        buf.append("??{}? {}?".format(art["section"], st))
                buf.append(art["content"].strip())
                chunk_text = "\n".join(buf)

                chunks.append({"text": chunk_text, "metadata": metadata})

            logger.info(
                '?? "%s" ????????: %d ? / %d ? / %d ? -> %d ??',
                title,
                len(doc["chapters"]),
                len(doc["sections"]),
                len(doc["articles"]),
                len(chunks),
            )

        else:
            logger.info("???????????X??????????")
            lines = text.split("\n")
            current = []
            for line in lines:
                current.append(line)
                combined = "\n".join(current)
                if len(combined) > 800 and re.search(r"?[????????????\d]+[??]", line.strip()):
                    chunks.append({
                        "text": combined,
                        "metadata": {
                            "source": source,
                            "title": title,
                            "chunk_index": len(chunks),
                        },
                    })
                    current = []
            if current:
                chunks.append({
                    "text": "\n".join(current),
                    "metadata": {
                        "source": source,
                        "title": title,
                        "chunk_index": len(chunks),
                    },
                })
            logger.info('?? "%s" ??????: %d ?', title, len(chunks))

        return chunks

    def _extract_article_number(self, text: str) -> str:
        match = re.search(r"?([????????????\d]+)?", text[:80])
        return "?{}?".format(match.group(1)) if match else ""
