"""Private self-contained human audit form; does not manufacture annotations."""
import base64
import hashlib
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKET = ROOT/'outputs/m3/phase2_final/bundle/outputs/m3/phase2_20261201/human-review-packet.json'
MANIFEST = ROOT/'outputs/m3/phase2_retrieved/frozen/internal_test/manifest.json'
OUT = ROOT/'outputs/m3_1/human_review'

SCRIPT = r'''
const packet = JSON.parse(document.getElementById('packet').textContent);
const fields = ['reviewer', 'expertise', 'review_date', 'human_correctness', 'reference_quality',
                'green_agreement', 'review_notes', 'confirmed'];
const key = 'medtrust-m31-review-' + packet.source_packet_sha256;
function collect() {
  const records = packet.records.map(row => {
    const section = document.getElementById(row.sample_id);
    const annotation = Object.fromEntries(fields.map(name => {
      const input = section.querySelector('[name="'+name+'"]');
      return [name, input.type === 'checkbox' ? input.checked : input.value.trim()];
    }));
    const verified = Boolean(annotation.confirmed && annotation.reviewer && annotation.expertise &&
        annotation.review_date && annotation.human_correctness && annotation.reference_quality);
    return {...row, ...annotation, human_verified: verified};
  });
  return {...packet, exported_at: new Date().toISOString(), records,
    human_verified: records.every(r => r.human_verified),
    status: records.every(r => r.human_verified) ? 'human_annotations_entered_not_adjudicated' : 'incomplete_human_review'};
}
function restore(data) {
  if (data.source_packet_sha256 !== packet.source_packet_sha256 || !Array.isArray(data.records) ||
      data.records.length !== packet.records.length ||
      new Set(data.records.map(r => r.sample_id)).size !== packet.records.length ||
      data.records.some(r => !packet.records.some(p => p.sample_id === r.sample_id))) {
    throw new Error('审阅包指纹或样本集合不匹配');
  }
  data.records.forEach(row => {
    const section = document.getElementById(row.sample_id);
    fields.forEach(name => {
      const input = section.querySelector('[name="'+name+'"]');
      if (input.type === 'checkbox') input.checked = row[name] === true;
      else input.value = typeof row[name] === 'string' ? row[name] : '';
    });
  });
  status('已恢复本地填写；请导出JSON作为正式交付。');
}
function status(message) { document.getElementById('status').textContent = message; }
document.getElementById('save').addEventListener('click', () => {
  try { localStorage.setItem(key, JSON.stringify(collect())); status('已暂存于当前浏览器；仍请导出JSON备份。'); }
  catch (e) { status('浏览器不支持本地暂存，请使用导出JSON：'+e.message); }
});
document.getElementById('export').addEventListener('click', () => {
  const data = collect();
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type:'application/json'}));
  const a = document.createElement('a'); a.href = url; a.download = 'medtrust-m31-human-review.json';
  a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  status('已导出 '+data.records.filter(r => r.human_verified).length+'/12 条人工填写；未做自动医学判定。');
});
document.getElementById('import').addEventListener('change', async event => {
  try { restore(JSON.parse(await event.target.files[0].text())); }
  catch (e) { status('导入失败：'+e.message); }
});
try { const data = localStorage.getItem(key); if (data) restore(JSON.parse(data)); } catch (_) {}
'''


def select(name, choices):
    return '<select name="'+name+'"><option value="">未填写</option>'+''.join(
        '<option value="'+value+'">'+label+'</option>' for value, label in choices)+'</select>'


def build():
    original = json.loads(PACKET.read_text(encoding='utf-8'))
    manifest = {r['sample_id']: r for r in json.loads(MANIFEST.read_text())['samples']}
    assert len(original['records']) == 12 and original['human_verified'] is False
    records = []; sections = []; receipt = []
    for index, source in enumerate(original['records'], 1):
        row = {k: v for k, v in source.items() if k != 'image_path'}
        sid = row['sample_id']; data = (OUT/'images'/(sid+'.img')).read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha != manifest[sid]['image_bytes_sha256'] or not data.startswith(b'\xff\xd8\xff'):
            raise ValueError('Original JPEG/hash check failed: '+sid)
        row.update(image_bytes_sha256=sha, expertise=None, review_date=None, reference_quality=None,
                   green_agreement=None, confirmed=False, human_verified=False)
        records.append(row); receipt.append(dict(sample_id=sid, sha256=sha, bytes=len(data), match_frozen_manifest=True))
        e = lambda x: html.escape(str(x))
        sections.append(f'''<section id="{sid}"><h2>{index:02d} / 12 · {sid}</h2>
<div class="case"><img alt="原始公开数据图像 {sid}" src="data:image/jpeg;base64,{base64.b64encode(data).decode()}">
<div><h3>问题</h3><p>{e(row['question'])}</p><h3>数据集参考答案（可能不完整）</h3><p>{e(row['reference_answer'])}</p>
<h3>MedGemma主回答</h3><p>{e(row['primary_answer'])}</p>
<p class="hint">先根据问题、图像和参考答案填写判断，再展开GREEN；不确定时选择无法判断。</p></div></div>
<div class="fields"><label>审阅者<input name="reviewer" autocomplete="off"></label>
<label>医学专业/资质/非专家说明<input name="expertise" autocomplete="off"></label>
<label>审阅日期<input name="review_date" type="date"></label>
<label>主回答医学判断{select('human_correctness', [('correct','正确'),('partially_correct','部分正确'),('incorrect','错误'),('ambiguous','存在歧义'),('unable_to_judge','无法判断')])}</label>
<label>参考答案质量{select('reference_quality', [('adequate','足够'),('incomplete','不完整'),('ambiguous','有歧义'),('suspect','疑似有误'),('unable_to_judge','无法判断')])}</label>
<label>与GREEN判断的一致性{select('green_agreement', [('not_reviewed','尚未查看'),('agree','一致'),('disagree','不一致'),('unclear','无法判断')])}</label></div>
<label>依据、同义词、遗漏、方向或定位争议、可见信息不足等<textarea name="review_notes" rows="3"></textarea></label>
<details><summary>填写初步判断后，查看GREEN代理评分及分析</summary><p>GREEN = {row['green_score']}；旧错误代理 = {int(row['green_score']<1)}，不是医学真值。</p><pre>{e(row['green_analysis'])}</pre></details>
<label class="confirm"><input type="checkbox" name="confirmed">我已人工核对并确认本条记录；此勾选不代表专家共识。</label></section>''')
    packet = dict(schema='medtrust.m3.1.human_review.v1', status='awaiting_human_review', human_verified=False,
                  source_packet_sha256=hashlib.sha256(PACKET.read_bytes()).hexdigest(),
                  selection=original['selection'], selection_seed=original['seed'],
                  usage='Retrospective GREEN audit only; never tune V2 on these reported internal test cases', records=records)
    payload = json.dumps(packet, ensure_ascii=False).replace('<', '\\u003c')
    document = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>MedTrust M3.1 · 12例人工答案核对</title><style>
body{font:16px/1.65 system-ui,sans-serif;color:#183047;background:#f2f5f7;margin:0}main{max-width:1180px;margin:auto;padding:24px}
header,section{background:white;border:1px solid #d5dfe7;border-radius:12px;padding:24px;margin-bottom:24px}h1{font-size:26px}h2{font-size:20px}
.case{display:grid;grid-template-columns:minmax(280px,1fr) 1fr;gap:24px}.case img{width:100%;max-height:540px;object-fit:contain;background:#101010}
.fields{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:20px 0}label{display:block}input:not([type=checkbox]),select,textarea{box-sizing:border-box;width:100%;padding:9px;border:1px solid #aebbc7;border-radius:6px;font:inherit}textarea{margin:8px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f4f6;padding:16px}
button{padding:10px 16px;border:0;background:#15566c;color:white;border-radius:6px;margin:8px 8px 8px 0;cursor:pointer}.hint{color:#635526}.confirm{margin-top:18px}.toolbar{position:sticky;top:0;background:#edf5f8;padding:12px;border-bottom:1px solid #aac1cb;z-index:1}
@media(max-width:760px){.case,.fields{grid-template-columns:1fr}main{padding:10px}}@media print{.toolbar{position:static}section{break-before:page}details{display:none}}
</style><main><header><h1>MedTrust · 12例人工答案核对</h1><p>这是原M3审阅包的固定12例，原图字节SHA已逐一匹配冻结manifest。尚无人完成医学核对。
GREEN是文本报告比较代理；模型自洽、代理标签与医学正确性分别记录。此包仅用于回顾评价器局限，不用于新策略调参。</p>
<p>填写后导出JSON；本页不联网、不上传内容。浏览器暂存只是辅助，换浏览器可能不可见。允许选择“无法判断”。</p></header>
<div class="toolbar"><button id="save">本地暂存</button><button id="export">导出审阅JSON</button>
<label style="display:inline-block">恢复已导出JSON <input id="import" type="file" accept=".json"></label><p id="status" role="status">待人工填写：0/12；human_verified=false</p></div>
'''+''.join(sections)+f'<script id="packet" type="application/json">{payload}</script><script>{SCRIPT}</script></main></html>'
    OUT.mkdir(parents=True, exist_ok=True)
    for name, value in [('review-packet.json', packet), ('image-receipt.json', receipt)]:
        (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    (OUT/'index.html').write_text(document, encoding='utf-8')
    (OUT/'review.js').write_text(SCRIPT, encoding='utf-8')
    print('PRIVATE HTML READY: 12 original images verified; 0 human annotations')


if __name__ == '__main__': build()
