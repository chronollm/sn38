"""
TEE authentication via RA-TLS.

The validator obtains a TLS certificate with attestation embedded (RA-TLS)
from the dstack SDK. This cert is used as a client certificate for mTLS
with the backend. The attestation is in X.509 extensions — no separate
headers needed, TLS handles replay protection natively.

Retries indefinitely on backend downtime.
"""

import logging
import os
import tempfile

import requests

logger = logging.getLogger(__name__)
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class ValidatorSession:

    def __init__(self, backend_url: str, hotkey: str = "unknown"):
        self.backend_url = backend_url
        self._cert_path = None
        self._key_path = None
        self._attested = False

        cert, key = os.environ.get("TEE_CLIENT_CERT"), os.environ.get("TEE_CLIENT_KEY")
        if cert and key:
            # Validator run outside a TEE, authenticated by a certificate the
            # backend pins. No attestation is produced or claimed.
            for path in (cert, key):
                if not os.path.isfile(path):
                    raise SystemExit(f"TEE_CLIENT_CERT/KEY set but {path} is missing")
            self._cert_path, self._key_path = cert, key
            logger.warning("Using a pinned client certificate - no TEE attestation")
        elif os.environ.get("SKIP_TEE", "").lower() in ("1", "true"):
            logger.warning("SKIP_TEE enabled — running without TEE authentication")
        else:
            self._init_tee(hotkey)

        self.session = requests.Session()
        if self._cert_path and self._key_path:
            self.session.cert = (self._cert_path, self._key_path)
        retry = Retry(
            total=None,
            backoff_factor=5,
            backoff_max=300,
            status_forcelist=[400, 500, 502, 503, 504],
        )
        self.session.mount("http://", HTTPAdapter(max_retries=retry))
        self.session.mount("https://", HTTPAdapter(max_retries=retry))

    @staticmethod
    def _issue_ra_tls_cert(hotkey):
        """Ask the guest for an RA-TLS client cert, whatever the SDK generation.

        dstack-sdk 0.6 renamed get_tls_key to issue_cert and moved the guest API
        from / to /v1/. A dstack-0.5.x guest OS does not serve /v1/, so try the
        newer endpoint first and fall back. Both return key + certificate_chain.
        """
        import dstack_sdk

        attempts = []
        if hasattr(dstack_sdk, "DstackClientV1"):
            attempts.append((dstack_sdk.DstackClientV1, "issue_cert"))
        attempts.append((getattr(dstack_sdk, "DstackClientV0", dstack_sdk.DstackClient),
                         "get_tls_key"))

        last = None
        for cls, method in attempts:
            try:
                return getattr(cls(timeout=120), method)(
                    subject=hotkey,
                    usage_ra_tls=True,
                    usage_client_auth=True,
                    with_app_info=True,
                )
            except Exception as e:
                last = e
                logger.warning(f"[TEE] {cls.__name__}.{method}: {type(e).__name__}: {e}")
        raise last

    def _init_tee(self, hotkey):
        try:
            result = self._issue_ra_tls_cert(hotkey)

            cert_pem = "\n".join(result.certificate_chain)
            key_pem = result.key

            cert_file = tempfile.NamedTemporaryFile(suffix=".pem", delete=False, mode="w")
            cert_file.write(cert_pem)
            cert_file.close()
            self._cert_path = cert_file.name

            key_file = tempfile.NamedTemporaryFile(suffix=".pem", delete=False, mode="w")
            key_file.write(key_pem)
            key_file.close()
            self._key_path = key_file.name
            self._attested = True
        except Exception as e:
            logger.error(f"[TEE] get_tls_key failed: {type(e).__name__}: {e}")

    @property
    def is_tee(self) -> bool:
        """True only when the cert carries an attestation, not merely a cert."""
        return self._attested

    def _check_forbidden(self, resp: requests.Response):
        if resp.status_code == 403:
            detail = resp.json().get("detail", "Unknown reason")
            logger.error(f"Backend rejected this validator (403): {detail}")
            logger.error("Your TEE image is not authorized. Update your validator or contact the subnet owner.")
            raise SystemExit(1)

    def get(self, path: str, **kwargs) -> requests.Response:
        resp = self.session.get(f"{self.backend_url}{path}", **kwargs)
        self._check_forbidden(resp)
        return resp

    def post(self, path: str, json_data=None) -> requests.Response:
        resp = self.session.post(f"{self.backend_url}{path}", json=json_data)
        self._check_forbidden(resp)
        return resp
