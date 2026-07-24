"""法律文本抓取入库脚本"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.pipeline.fetcher import LegalTextFetcher
from app.pipeline.slicer import DocumentSlicer
from app.pipeline.question_predictor import QuestionPredictor
from app.database.vector_store import vector_store
from app.config import settings

FETCH_TASKS = [
    {"name": "企业所得税法", "url": "https://flk.npc.gov.cn/detail2.html?ZmY4MDgxODE3NTJiN2Q0YTAxNzVlNDc2NmJhYjA5NTk", "title": "中华人民共和国企业所得税法"},
    {"name": "个人所得税法", "url": "https://flk.npc.gov.cn/detail2.html?ZmY4MDgxODE3NTJiN2Q0YTAxNzVlNDc2NTcyYzA5NTk", "title": "中华人民共和国个人所得税法"},
    {"name": "公司法", "url": "https://flk.npc.gov.cn/detail2.html?ZmY4MDgxODE3OTU3YjY3YTAxNzk4ZDI3MDQ1YjA4Njg", "title": "中华人民共和国公司法"},
    {"name": "税收征收管理法", "url": "https://flk.npc.gov.cn/detail2.html?ZmY4MDgxODE3NTJiN2Q0YTAxNzVlNDc3ODhiYjA5NTk", "title": "中华人民共和国税收征收管理法"},
    {"name": "会计法", "url": "https://flk.npc.gov.cn/detail2.html?ZmY4MDgxODE3NTJiN2Q0YTAxNzVlNDc3NzdjYjA5NTk", "title": "中华人民共和国会计法"},
    {"name": "增值税暂行条例", "url": "https://flk.npc.gov.cn/detail2.html?ZmY4MDgxODE3NTJiN2Q0YTAxNzVlNDc3NzZiYjA5NTk", "title": "中华人民共和国增值税暂行条例"},
]


def seed_all():
    fetcher = LegalTextFetcher()
    slicer = DocumentSlicer()
    predictor = QuestionPredictor()

    for task in FETCH_TASKS:
        print(f"\n=== 抓取: {task['name']} ===")
        text = fetcher.fetch(task["url"])
        if not text:
            print(f"  [跳过] 无法抓取 {task['name']}")
            continue

        fetcher.fetch_and_save(task["name"], task["url"])
        chunks = slicer.slice_document(text, source=task["name"], title=task["title"])
        chunks = predictor.predict_batch(chunks)

        texts = [c["text"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        ids = vector_store.add_chunks(texts, metadatas)
        print(f"  入库: {len(chunks)} 个切片")

    fetcher.close()
    print(f"\n全部完成！向量库共 {vector_store.count()} 个切片")


if __name__ == "__main__":
    seed_all()