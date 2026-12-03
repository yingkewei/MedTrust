"""Gradio frontend isolated from model dependencies; loopback backend only."""
import argparse,base64,json,os,time,urllib.request,urllib.error,uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
UI_VERSION='m4.ui.v3.2'


def request_backend(url,payload):
    if not url.startswith('http://127.0.0.1:'):raise ValueError('Backend must be loopback')
    req=urllib.request.Request(url+'/analyze',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json','X-MedTrust-Local':'1'})
    for attempt in range(900):
        try:
            with urllib.request.urlopen(req,timeout=900) as response:return json.load(response)
        except urllib.error.HTTPError as e:
            if e.code!=409:raise
            time.sleep(1)  # admission wait only; backend has not generated
    raise TimeoutError('GPU queue wait exceeded limit')


def build_app(backend,temp,docs):
    import gradio as gr
    from research.m4.history import confirmation_summary
    temp=Path(temp).resolve();temp.mkdir(parents=True,exist_ok=True)
    modes={'快速固定预算 · F11C':'F11C','自适应预算（实验性）· D2NC':'D2NC','完整固定预算 · F21C':'F21C'}
    def analyze(image,question,mode,strict,consent,cache):
        started=time.perf_counter()
        download=None
        try:
            if not consent:raise ValueError('请确认图像为公开获许可、去标识的研究资料；不接收私人临床或可识别患者资料。')
            if not image or not question or not question.strip():raise ValueError('请上传PNG/JPEG并输入英文问题。')
            imagepath=Path(image).resolve()
            if not imagepath.is_relative_to(temp):raise ValueError('Invalid upload location')
            if imagepath.is_file():
                data=imagepath.read_bytes();cache=dict(path=str(imagepath),data=base64.b64encode(data).decode())
            elif cache and cache['path']==str(imagepath):data=base64.b64decode(cache['data'])
            else:raise ValueError('图像缓存已过期，请重新上传。')
            if len(data)>10*1024*1024:raise ValueError('图像超过10MiB限制。')
            payload=dict(image_base64=base64.b64encode(data).decode(),question=question,
                method=modes[mode],strict=strict=='严格拒答',seed=42,research_only=True)
            yield '正在准备推理；尚无可靠性结论。',{'phase':'connecting'},[],[],{},'',cache
            with ThreadPoolExecutor(max_workers=1) as executor:
                pending=executor.submit(request_backend,backend,payload)
                while not pending.done():
                    try:
                        with urllib.request.urlopen(backend+'/health',timeout=2) as r:health=json.load(r)
                        progress=health.get('progress',{'phase':health['status']})
                    except Exception:progress={'phase':'connecting'}
                    yield 'GPU服务：'+progress.get('phase','running'),progress,gr.skip(),gr.skip(),gr.skip(),gr.skip(),cache
                    time.sleep(1)
                response=pending.result()
            result=response['result']
            result['ui_version']=UI_VERSION
            result['ui_request_wall_seconds']=time.perf_counter()-started
            answer=result.get('final_answer') or (result.get('candidate_answer') if not result['strict'] else None)
            label='严格拒答：未得到满足冻结风险策略的答案。' if result['strict'] and answer is None else '未经可靠性验证的模型候选回答'
            text=label+('\n\n'+answer if answer else '')
            if result['strict'] and answer: text='按冻结代理策略接受（不等于医学可靠性保证）\n\n'+answer
            metrics=dict(raw_signals=result['raw_signals'],policy_action=result['policy_action'],
                candidates=result['generated_candidates'],generation_calls=result['generation_calls'],nli_forwards=result['nli_forwards'],
                inference_core_seconds=round(result['elapsed_ms']/1000,3),ui_request_wall_seconds=round(result['ui_request_wall_seconds'],3),medgemma_peak_mib=result['medgemma_peak_mib'],nli_peak_mib=result['nli_peak_mib'],
                stages=result['stages'],versions=result['versions'])
            # Export only the public allowlist, never an image, raw trace or filesystem path.
            encoded=base64.b64encode(json.dumps(result,ensure_ascii=False,indent=2).encode()).decode()
            download='<a download="medtrust-analysis.json" href="data:application/json;base64,'+encoded+'">下载单次分析 JSON</a>'
            candidates=[[r['id'],r['group'],r['cluster'],r['text']] for r in result['candidates']]
            clusters=[[r['cluster'],r['original_weight'],r['perturbed_weight'],r.get('vase_weight'),r.get('candidate_count')] for r in result['clusters']]
            yield text,metrics,candidates,clusters,result,download,cache
            return
        except (ValueError,KeyError) as e:
            error=dict(status='error',code='invalid_input',message=str(e))
        except urllib.error.HTTPError as e:
            try:error=json.loads(e.read())
            except Exception:error=dict(status='error',code='backend_error')
        except Exception:error=dict(status='error',code='model_unavailable',message='推理服务或GPU暂不可用，请检查运行状态。')
        yield '分析未完成：'+error.get('message',error['code']),error,[],[],error,'',cache
    # Gradio must reopen its upload before invoking this function on repeat.
    # Do not unlink files owned by its preprocessor; use its bounded cache.
    with gr.Blocks(title='MedTrust · Research',delete_cache=(60,600)) as demo:
        cache=gr.State(value=None,time_to_live=600)
        gr.Markdown('# MedTrust\n医学视觉问答研究系统 · MedGemma-4B-IT · 固定版本\n\n仅接收有合法许可、无个人标识的研究/教学资料。模型候选不是可信诊断；原始风险信号不是医学正确概率。')
        with gr.Tab('影像分析'):
            with gr.Row():
                with gr.Column(scale=1):
                    image=gr.Image(type='filepath',sources=['upload'],format='png',label='上传与预览 · PNG/JPEG ≤10MiB')
                    question=gr.Textbox(label='English question',placeholder='What abnormality is visible?',lines=3,max_lines=6)
                    mode=gr.Dropdown(list(modes),value='完整固定预算 · F21C',label='分析模式')
                    strict=gr.Radio(['研究分析','严格拒答'],value='严格拒答',label='输出策略')
                    consent=gr.Checkbox(label='我确认这是公开获许可、去标识的研究图像，不含私人临床或患者身份信息。')
                    button=gr.Button('开始分析',variant='primary')
                with gr.Column(scale=2):
                    answer=gr.Textbox(label='回答状态与研究候选',interactive=False,lines=6)
                    metrics=gr.JSON(label='风险信号、预算阶段、停止原因、耗时与显存')
            with gr.Accordion('候选与语义簇 · 严格拒答时隐藏答案文本',open=False):
                candidates=gr.Dataframe(headers=['ID','组','语义簇','候选回答'],interactive=False)
                clusters=gr.Dataframe(headers=['语义槽位','原图归一化权重（非医学概率）','扰动图权重','VASE放大分布权重','候选数'],interactive=False)
            with gr.Accordion('配置与单次JSON导出',open=False):
                result=gr.JSON(label='研究记录（不含图像）');download=gr.HTML()
            outputs=[answer,metrics,candidates,clusters,result,download]
            event=button.click(analyze,[image,question,mode,strict,consent,cache],outputs+[cache],api_name='analyze',concurrency_limit=1)
            for control in (mode,strict,question):
                control.change(lambda:('输入已改变，请重新分析。',{},[],[],{},''),outputs=outputs,cancels=[event],queue=False,api_visibility='private')
            image.change(lambda:('图像已改变，请重新分析。',{},[],[],{},'',None),outputs=outputs+[cache],cancels=[event],queue=False,api_visibility='private')
        with gr.Tab('已验证实验与消融'):
            gr.Markdown('历史M3.1：30张验证图、seed42，校准拟合/研究数据；不是独立测试。F21C为可靠性研究默认基线，D2NC为实验模式，D2C为探针消融。所有接受阈值None。')
            for name in ('m3_1_online_cost.png','m3_1_stability_rcc.png','m3_1_pilot_cost.png'):
                path=Path(docs)/'assets'/name
                if path.is_file():gr.Image(value=str(path),label=name,interactive=False)
            summary=Path(docs)/'m3_1_online_results.json'
            if summary.is_file():
                values=json.loads(summary.read_text())
                gr.Dataframe(value=[[n,c['mean_e2e_s'],c['candidates'],c['nli_forwards']] for n,c in values['costs'].items()],headers=['模式','平均秒/图','总候选','NLI实际forward'],interactive=False)
            gr.Markdown('### 独立确认性结果（完成后可刷新，不读取原始测试问答）')
            for name in ('m4_confirmatory_cost.png','m4_confirmatory_rcc.png','m4_confirmatory_budget.png'):
                path=Path(docs)/'assets'/name
                if path.is_file():gr.Image(value=str(path),label=name,interactive=False)
            summary_status,summary_rows=confirmation_summary(temp.parents[1])
            status=gr.Markdown(summary_status)
            latest=gr.Dataframe(value=summary_rows,headers=['方法','图像组数','冻结校准AUROC','AP','推理核心秒/图','HTTP墙钟秒/图','NLI实际forward','实际接受覆盖率'],interactive=False)
            refresh=gr.Button('刷新独立实验汇总')
            refresh.click(lambda:confirmation_summary(temp.parents[1]),outputs=[status,latest],api_name='confirmation_summary')
        with gr.Tab('使用与限制'):
            gr.Markdown('快速：1主+5原图+5扰动。完整：1主+10原图+10扰动。自适应：11→21，复用候选和NLI缓存。\n\n严格模式遵循冻结验证策略，阈值None时拒答且不显示候选为最终结论。研究模式显示明确标记的未经可靠性验证候选。GREEN只用于离线代理评估；人工核对尚未完成。\n\n服务仅绑定localhost，远程通过SSH端口转发访问。不启用share，JSON由浏览器下载。仅获许可研究图像进入批准目录内的Gradio临时缓存；文件超过10分钟后由每60秒清理任务删除，会话RAM缓存最多10分钟。缓存过期请重新上传。不写入实验记录或Git，禁止上传真实患者资料。')
    return demo.queue(max_size=8,default_concurrency_limit=1)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--backend',default='http://127.0.0.1:8765');p.add_argument('--port',type=int,default=7860)
    a=p.parse_args();root=a.root.resolve();temp=root/'.tmp/gradio-m4';temp.mkdir(parents=True,exist_ok=True)
    os.environ.update(GRADIO_TEMP_DIR=str(temp),GRADIO_ANALYTICS_ENABLED='False',HF_HUB_OFFLINE='1')
    source=Path(__file__).resolve().parents[2]
    import sys
    sys.path.insert(0,str(source))
    app=build_app(a.backend,temp,source/'docs')
    app.launch(server_name='127.0.0.1',server_port=a.port,share=False,inbrowser=False,
        run_history=False,footer_links=['gradio'],
        allowed_paths=[str(source/'docs/assets')],
        blocked_paths=[str(root/n) for n in ('models_cache','data','configs','external','.cache','outputs/m4/confirmation-r01','outputs/m3','outputs/m3_1')],
        max_file_size='10mb',show_error=False,state_session_capacity=16)
