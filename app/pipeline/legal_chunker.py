# Legal document chunking strategy — standalone module
# Supports: article-level, chapter-level, section-level slicing
# Outputs: chunk files + legal_index.json knowledge base index

import re
import os
import json
import hashlib

# Chinese numeral mapping
_CN_NUM = {'零':0,'一':1,'二':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9,'十':10,'百':100,'千':1000}

_CHAPTER_RE = re.compile(r'第\s*([一二三四五六七八九十百千\d]+)\s*章\s*(.*?)$')
_SECTION_RE = re.compile(r'第\s*([一二三四五六七八九十百千\d]+)\s*节\s*(.*?)$')
_ARTICLE_RE = re.compile(r'第\s*([一二三四五六七八九十百千\d]+)\s*条\s*(.*?)$')


def _cn_to_int(s):
    """Convert Chinese numeral string to int. '一百二十三' -> 123"""
    s = s.strip()
    if not s: return 0
    if s.isdigit(): return int(s)
    result, temp = 0, 0
    for ch in s:
        if ch in _CN_NUM:
            n = _CN_NUM[ch]
            if n >= 10:
                result += (temp or 1) * n if temp else n
                temp = 0
            else:
                temp += n
    return result + temp


def detect_legal_structure(filepath):
    """Quick check: does this file look like a Chinese legal document?"""
    try:
        with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
            content = f.read(32768)
        markers = len(re.findall(r'第\s*[一二三四五六七八九十百千\d]+\s*[章条]', content))
        return markers >= 3
    except Exception:
        return False


def parse_legal_document(filepath):
    """
    Parse a Chinese legal document into its hierarchical structure.
    Returns (doc_dict, raw_lines)
    """
    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        lines = f.readlines()

    # Detect document title from first non-empty line
    title = ''
    for line in lines:
        s = re.sub(r'[\ufeff\u3000]', '', line).strip()
        if s:
            title = s
            break

    doc = {
        'title': title,
        'chapters': [],
        'sections': [],
        'articles': [],
        'current_chapter': None,
        'current_section': None,
    }

    for i, line in enumerate(lines):
        s = line.strip()
        if not s:
            continue

        m = _CHAPTER_RE.match(s)
        if m:
            doc['chapters'].append({
                'number': _cn_to_int(m.group(1)),
                'title': m.group(2).strip(),
                'line': i,
            })
            doc['current_chapter'] = doc['chapters'][-1]['number']
            continue

        m = _SECTION_RE.match(s)
        if m:
            doc['sections'].append({
                'number': _cn_to_int(m.group(1)),
                'title': m.group(2).strip(),
                'line': i,
                'chapter': doc['current_chapter'],
            })
            doc['current_section'] = doc['sections'][-1]['number']
            continue

        m = _ARTICLE_RE.match(s)
        if m:
            num = _cn_to_int(m.group(1))
            preview = m.group(2).strip()[:120]
            # Collect all lines belonging to this article
            art_lines = [line]
            j = i + 1
            while j < len(lines):
                if _ARTICLE_RE.match(lines[j].strip()):
                    break
                art_lines.append(lines[j])
                j += 1
            doc['articles'].append({
                'number': num,
                'content': ''.join(art_lines),
                'content_preview': preview,
                'line': i,
                'line_end': j - 1,
                'chapter': doc['current_chapter'],
                'section': doc['current_section'],
            })

    return doc, lines


def chunk_by_legal(filepath, output_dir, granularity='article'):
    """法律法规语义切片。

    granularity: 'article' (default) — 每一条一个文件
                 'chapter' — 每章合并为一个文件
                 'section' — 每节合并为一个文件

    Output: chunk files + legal_index.json knowledge base index
    """
    from chunker import md5_of_text, write_manifest, chunk_content_aware

    doc, _ = parse_legal_document(filepath)

    if not doc['articles']:
        print('[WARN] 未检测到法律结构（无第X条），回退到内容感知')
        return chunk_content_aware(filepath, output_dir)

    manifest = {
        'source_file': os.path.abspath(filepath),
        'strategy': 'legal',
        'parameters': {'granularity': granularity},
        'total_chunks': 0,
        'chunks': [],
    }
    os.makedirs(output_dir, exist_ok=True)

    def ch_title(num):
        for c in doc['chapters']:
            if c['number'] == num:
                return c['title']
        return ''

    def sc_title(num):
        for s in doc['sections']:
            if s['number'] == num:
                return s['title']
        return ''

    index = 0

    # ── Article-level chunking (default) ──
    if granularity == 'article':
        for art in doc['articles']:
            index += 1
            buf = []
            if art['chapter']:
                t = ch_title(art['chapter'])
                if t:
                    buf.append('【第{}章 {}】\n'.format(art['chapter'], t))
            if art['section']:
                t = sc_title(art['section'])
                if t:
                    buf.append('【第{}节 {}】\n'.format(art['section'], t))
            buf.append(art['content'].strip())
            content = '\n'.join(buf)
            fname = 'chunk_{:03d}_第{}条.txt'.format(index, art['number'])
            path = os.path.join(output_dir, fname)
            with open(path, 'w', encoding='utf-8') as f:
                f.write(content)
            manifest['chunks'].append({
                'index': index,
                'file': os.path.abspath(path),
                'size_bytes': len(content.encode('utf-8')),
                'type': 'article',
                'article_number': art['number'],
                'chapter': art['chapter'],
                'section': art['section'],
                'content_preview': art['content_preview'],
                'md5': md5_of_text(content),
            })

    # ── Chapter-level chunking ──
    elif granularity == 'chapter':
        ch_groups = {}
        for a in doc['articles']:
            key = a['chapter'] or 0
            ch_groups.setdefault(key, []).append(a)
        for key in sorted(ch_groups):
            arts = ch_groups[key]
            index += 1
            buf = []
            if key:
                buf.append('第{}章 {}\n\n'.format(key, ch_title(key)))
            for a in arts:
                buf.append(a['content'])
            content = ''.join(buf)
            nums = [a['number'] for a in arts]
            fname = 'chunk_{:03d}_第{}章_{}-{}条.txt'.format(index, key, nums[0], nums[-1])
            path = os.path.join(output_dir, fname)
            with open(path, 'w', encoding='utf-8') as f:
                f.write(content)
            manifest['chunks'].append({
                'index': index,
                'file': os.path.abspath(path),
                'size_bytes': len(content.encode('utf-8')),
                'type': 'chapter',
                'chapter': key,
                'articles': nums,
                'md5': md5_of_text(content),
            })

    # ── Section-level chunking ──
    elif granularity == 'section':
        sec_groups = {}
        for a in doc['articles']:
            key = 'ch{}_sec{}'.format(a['chapter'] or 0, a['section'] or 0)
            sec_groups.setdefault(key, []).append(a)
        for key in sorted(sec_groups):
            arts = sec_groups[key]
            index += 1
            buf = []
            ch = arts[0]['chapter']
            sc = arts[0]['section']
            if ch:
                buf.append('第{}章 {}\n'.format(ch, ch_title(ch)))
            if sc:
                buf.append('第{}节 {}\n'.format(sc, sc_title(sc)))
            buf.append('')
            for a in arts:
                buf.append(a['content'])
            content = '\n'.join(buf)
            nums = [a['number'] for a in arts]
            fname = 'chunk_{:03d}_ch{}_sec{}.txt'.format(index, ch, sc)
            path = os.path.join(output_dir, fname)
            with open(path, 'w', encoding='utf-8') as f:
                f.write(content)
            manifest['chunks'].append({
                'index': index,
                'file': os.path.abspath(path),
                'size_bytes': len(content.encode('utf-8')),
                'type': 'section',
                'chapter': ch,
                'section': sc,
                'articles': nums,
                'md5': md5_of_text(content),
            })

    manifest['total_chunks'] = index

    # ── Build legal_index.json (knowledge base index) ──
    li = {
        'document': doc['title'],
        'source_file': os.path.abspath(filepath),
        'granularity': granularity,
        'strategy': 'legal',
        'structure': {
            'chapters': [
                {'number': c['number'], 'title': c['title']} for c in doc['chapters']
            ],
            'sections': [
                {'number': s['number'], 'title': s['title'], 'chapter': s['chapter']}
                for s in doc['sections']
            ],
        },
        'statistics': {
            'total_articles': len(doc['articles']),
            'total_chapters': len(doc['chapters']),
            'total_sections': len(doc['sections']),
        },
        'chunks': [],
    }
    for c in manifest['chunks']:
        entry = {'index': c['index'], 'file': c['file'], 'type': c['type']}
        for k in ('article_number', 'articles', 'chapter', 'section'):
            if k in c:
                entry[k] = c[k]
        li['chunks'].append(entry)

    ipath = os.path.join(output_dir, 'legal_index.json')
    with open(ipath, 'w', encoding='utf-8') as f:
        json.dump(li, f, ensure_ascii=False, indent=2)

    manifest['legal_index_file'] = os.path.abspath(ipath)
    write_manifest(output_dir, manifest)

    print('  知识库索引: {}'.format(os.path.abspath(ipath)))
    print('  法律结构: {}章 / {}节 / {}条'.format(
        len(doc['chapters']), len(doc['sections']), len(doc['articles'])))
    return manifest


if __name__ == '__main__':
    import sys
    if len(sys.argv) < 3:
        print('Usage: python legal_chunker.py <input_file> <output_dir> [--granularity article|chapter|section]')
        sys.exit(1)
    g = 'article'
    if '--granularity' in sys.argv:
        idx = sys.argv.index('--granularity')
        if idx + 1 < len(sys.argv):
            g = sys.argv[idx + 1]
    chunk_by_legal(sys.argv[1], sys.argv[2], granularity=g)
