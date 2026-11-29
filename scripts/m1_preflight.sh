#!/usr/bin/env bash
# Read-only network and resource diagnostics. Does not access authentication files.
set -u
printf 'M1_PREFLIGHT_BEGIN\n'
date -u '+%Y-%m-%dT%H:%M:%SZ'
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu,driver_version --format=csv,noheader
python3 - <<'PY'
import json, os, socket, ssl, urllib.parse
for host in ('huggingface.co','cdn-lfs.huggingface.co','cas-bridge.xethub.hf.co','pypi.org','download.pytorch.org'):
    try:
        addresses=sorted(set(i[4][0] for i in socket.getaddrinfo(host,443,type=socket.SOCK_STREAM)))
        print(json.dumps({'dns_host':host,'addresses':addresses}))
    except Exception as e:
        print(json.dumps({'dns_host':host,'error_type':type(e).__name__}))
for name in ('HTTPS_PROXY','HTTP_PROXY','ALL_PROXY','https_proxy','http_proxy','all_proxy','NO_PROXY','no_proxy'):
    value=os.environ.get(name)
    if value:
        # Deliberately omit proxy credentials and no_proxy contents.
        item={'proxy_variable':name,'configured':True}
        if 'no_proxy' not in name.lower():
            parsed=urllib.parse.urlsplit(value if '://' in value else '//'+value)
            item.update({'scheme':parsed.scheme,'host':parsed.hostname,'port':parsed.port})
        print(json.dumps(item))
for host in ('huggingface.co','pypi.org'):
    try:
        with socket.create_connection((host,443),timeout=8) as sock:
            with ssl.create_default_context().wrap_socket(sock,server_hostname=host) as secured:
                print(json.dumps({'tls_host':host,'status':'ok','version':secured.version()}))
    except Exception as e:
        print(json.dumps({'tls_host':host,'error_type':type(e).__name__,'reason':str(e)[:180]}))
PY
for endpoint in https://huggingface.co/ https://huggingface.co/api/models/google/medgemma-4b-it https://pypi.org/simple/ https://download.pytorch.org/whl/cu124/; do
  printf 'DEFAULT %s\n' "$endpoint"
  curl -I -L -sS --connect-timeout 8 --max-time 15 -o /dev/null -w 'http=%{http_code} ip=%{remote_ip} dns=%{time_namelookup} tcp=%{time_connect} tls=%{time_appconnect} ssl=%{ssl_verify_result}\n' "$endpoint" 2>&1 || true
done
for family in -4 -6; do
  printf 'DIRECT %s HF\n' "$family"
  curl "$family" --noproxy '*' -I -sS --connect-timeout 6 --max-time 10 -o /dev/null -w 'http=%{http_code} ip=%{remote_ip} tcp=%{time_connect} tls=%{time_appconnect}\n' https://huggingface.co/ 2>&1 || true
done
printf 'STORAGE\n'
df -h "${MEDTRUST_ALLOWED_ROOT:-.}"
printf 'M1_PREFLIGHT_END\n'
