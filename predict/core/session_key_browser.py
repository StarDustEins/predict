"""通过浏览器钱包完成 Deposit Wallet 的 session key 授权。"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dotenv import load_dotenv
from eth_abi import encode
from eth_account import Account
from eth_account.messages import encode_typed_data
from eth_utils import keccak

from .config import DEFAULT_ENV_FILE

SESSION_PATH = Path(".session-key.json")
RELAYER = "https://relayer-v2.polymarket.com"


def _request(method: str, path: str, headers: dict[str, str], body: dict | None = None) -> dict:
    body_text = json.dumps(body, separators=(",", ":")) if body is not None else ""
    data = body_text.encode() if body is not None else None
    request_headers = {"User-Agent": "predict-session-key/1.0", **headers}
    if method == "POST":
        timestamp = str(int(time.time()))
        secret = os.environ["POLYMARKET_BUILDER_SECRET"]
        secret_bytes = base64.urlsafe_b64decode(secret + "=" * (-len(secret) % 4))
        message = f"{timestamp}{method}{path}{body_text}".encode()
        signature = base64.urlsafe_b64encode(
            hmac.new(secret_bytes, message, hashlib.sha256).digest()
        ).decode()
        request_headers.update({
            "POLY_BUILDER_API_KEY": os.environ["POLYMARKET_BUILDER_API_KEY"],
            "POLY_BUILDER_PASSPHRASE": os.environ["POLYMARKET_BUILDER_PASSPHRASE"],
            "POLY_BUILDER_TIMESTAMP": timestamp,
            "POLY_BUILDER_SIGNATURE": signature,
        })
    request = urllib.request.Request(
        RELAYER + path, data=data, method=method,
        headers=request_headers,
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Polymarket Relayer HTTP {exc.code}: {detail}") from exc


def _typed_data(wallet: str, nonce: int, deadline: int, call: dict) -> dict:
    return {
        "types": {
            "EIP712Domain": [
                {"name": "name", "type": "string"},
                {"name": "version", "type": "string"},
                {"name": "chainId", "type": "uint256"},
                {"name": "verifyingContract", "type": "address"},
            ],
            "Call": [
                {"name": "target", "type": "address"},
                {"name": "value", "type": "uint256"},
                {"name": "data", "type": "bytes"},
            ],
            "Batch": [
                {"name": "wallet", "type": "address"},
                {"name": "nonce", "type": "uint256"},
                {"name": "deadline", "type": "uint256"},
                {"name": "calls", "type": "Call[]"},
            ],
        },
        "primaryType": "Batch",
        "domain": {"name": "DepositWallet", "version": "1", "chainId": 137,
                   "verifyingContract": wallet},
        "message": {"wallet": wallet, "nonce": nonce, "deadline": deadline, "calls": [call]},
    }


def _prepare() -> dict:
    load_dotenv(DEFAULT_ENV_FILE, override=False)
    wallet = os.environ.get("POLYMARKET_WALLET_ADDRESS") or os.environ.get(
        "POLYMARKET_DEPOSIT_WALLET"
    )
    owner = os.environ.get("POLYMARKET_RELAYER_API_KEY_ADDRESS")
    relayer_key = os.environ.get("POLYMARKET_RELAYER_API_KEY")
    builder_values = (
        "POLYMARKET_BUILDER_API_KEY", "POLYMARKET_BUILDER_SECRET",
        "POLYMARKET_BUILDER_PASSPHRASE",
    )
    if not wallet or not owner or not relayer_key or any(
        not os.environ.get(name) for name in builder_values
    ):
        raise ValueError("浏览器授权需要钱包、Relayer API 和 Builder API 凭证")
    payload = json.loads(SESSION_PATH.read_text(encoding="utf-8"))
    session = payload["address"]
    headers = {"RELAYER_API_KEY": relayer_key, "RELAYER_API_KEY_ADDRESS": owner}
    query = "?" + urllib.parse.urlencode({"address": owner, "type": "WALLET"})
    nonce = int(_request("GET", "/v1/account/transactions/params" + query, headers)["nonce"])
    valid_until = int(time.time()) + 180 * 24 * 60 * 60
    deadline = int(time.time()) + 300
    selector = keccak(text="authorizeSessionSigner(address,uint256)")[:4]
    calldata = "0x" + (selector + encode(["address", "uint256"], [session, valid_until])).hex()
    call = {"target": wallet, "value": "0", "data": calldata}
    return {
        "wallet": wallet, "owner": owner, "session": session,
        "validUntil": str(valid_until), "nonce": str(nonce), "deadline": str(deadline),
        "call": call, "typedData": _typed_data(wallet, nonce, deadline, call),
        "headers": headers,
    }


PAGE = """<!doctype html><meta charset=utf-8><title>Polymarket session key</title>
<body><h2>Polymarket CLOB 会话密钥授权</h2><pre id=info></pre>
<button id=sign>连接钱包并签名</button><p id=status></p><script>
const challenge=%s;
const info=document.getElementById('info');
const statusEl=document.getElementById('status');
const signButton=document.getElementById('sign');
info.textContent=JSON.stringify({wallet:challenge.wallet, owner:challenge.owner,
  session:challenge.session, scope:'CLOB', validUntil:challenge.validUntil},null,2);
signButton.onclick=async()=>{const p=window.okxwallet||window.ethereum;
if(!p){statusEl.textContent='未检测到浏览器钱包';return}try{
const a=await p.request({method:'eth_requestAccounts'});const o=a[0];
if(o.toLowerCase()!=challenge.owner.toLowerCase())throw Error('钱包地址与 signer 不一致');
const s=await p.request({method:'eth_signTypedData_v4',
params:[o,JSON.stringify(challenge.typedData)]});
statusEl.textContent='签名已取得，正在提交...';
const r=await fetch('/submit',{method:'POST',headers:{'content-type':'application/json'},
body:JSON.stringify({signature:s})});const x=await r.json();
statusEl.textContent=r.ok
  ?'已提交，交易ID: '+(x.transactionId||x.operationId)
  :'失败: '+JSON.stringify(x)
}catch(e){statusEl.textContent='未提交: '+e.message}};
</script>"""


def run() -> None:
    challenge = _prepare()
    headers = challenge.pop("headers")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            body = (PAGE % json.dumps(challenge)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            try:
                size = int(self.headers.get("Content-Length", "0"))
                signature = json.loads(self.rfile.read(size))["signature"]
                recovered = Account.recover_message(
                    encode_typed_data(full_message=challenge["typedData"]), signature=signature,
                )
                if recovered.lower() != challenge["owner"].lower():
                    raise ValueError("签名地址与 signer 不一致")
                body = {
                    "walletAddress": challenge["wallet"],
                    "sessionSignerAddress": challenge["session"],
                    "scopes": ["CLOB"], "validUntil": challenge["validUntil"],
                    "nonce": challenge["nonce"], "deadline": challenge["deadline"],
                    "signature": signature,
                }
                result = _request("POST", "/v1/session-signers/authorizations",
                                  {**headers, "Content-Type": "application/json",
                                   "Idempotency-Key": secrets.token_hex(16)}, body)
                status, response = 200, result
            except Exception as exc:  # noqa: BLE001
                status, response = 400, {"error": str(exc)}
            data = json.dumps(response, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    print("请在浏览器打开 http://127.0.0.1:8765/，然后在钱包弹窗确认签名。")
    print(f"会话公钥: {challenge['session']}")
    webbrowser.open("http://127.0.0.1:8765/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
