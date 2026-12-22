"""Certificates for the phone page.

Phones allow a web page to use the camera only over https, and https needs a certificate.
This makes a small certificate authority for this laptop and, from it, the certificate of
the page. The authority is limited to addresses of private networks, so even if its key
leaked it could not be used to imitate a real website.
"""
from __future__ import annotations

import ipaddress
import socket
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

PRIVATE_NETWORKS = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16",
                    "127.0.0.0/8")


def lan_address() -> str | None:
    """The laptop's address in the Wi-Fi or hotspot network. Sends nothing."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))  # only asks Windows which network it would use
            address = s.getsockname()[0]
        except OSError:
            return None
    ip = ipaddress.ip_address(address)
    usable = any(ip in ipaddress.ip_network(n) for n in PRIVATE_NETWORKS)
    return address if usable and not ip.is_loopback and not ip.is_link_local else None


def _name(text: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, text)])


def _save(path: Path, key, certificate) -> None:
    path.with_suffix(".key").write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption()))
    path.with_suffix(".crt").write_bytes(
        certificate.public_bytes(serialization.Encoding.PEM))


def _load(path: Path):
    key = serialization.load_pem_private_key(path.with_suffix(".key").read_bytes(), None)
    return key, x509.load_pem_x509_certificate(path.with_suffix(".crt").read_bytes())


def _still_good(certificate) -> bool:
    return certificate.not_valid_after_utc > datetime.now(timezone.utc) + timedelta(days=7)


def _make_authority(path: Path, host: str):
    key = ec.generate_private_key(ec.SECP256R1())
    name, now = _name(f"VisionMate on {host}"), datetime.now(timezone.utc)
    allowed = [x509.IPAddress(ipaddress.ip_network(n)) for n in PRIVATE_NETWORKS]
    allowed += [x509.DNSName(n) for n in ("localhost", host, f"{host}.local")]
    certificate = (
        x509.CertificateBuilder().subject_name(name).issuer_name(name)
        .public_key(key.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1)).not_valid_after(now + timedelta(days=730))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(x509.NameConstraints(allowed, None), critical=True)
        .add_extension(x509.KeyUsage(False, False, False, False, False, True, True, False, False),
                       critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .sign(key, hashes.SHA256()))
    _save(path, key, certificate)
    return key, certificate


def ensure_certificates(folder: Path, address: str | None) -> tuple[Path, Path, Path]:
    """(page certificate, its key, authority certificate); renewed when the address changes."""
    folder.mkdir(parents=True, exist_ok=True)
    host = "".join(c for c in socket.gethostname().lower() if c.isalnum() or c == "-") or "laptop"
    ca_path, page_path = folder / "authority", folder / "page"
    try:
        ca_key, ca = _load(ca_path)
        if not _still_good(ca):
            raise ValueError
    except (OSError, ValueError):
        ca_key, ca = _make_authority(ca_path, host)
        page_path.with_suffix(".crt").unlink(missing_ok=True)

    addresses = {ipaddress.ip_address("127.0.0.1")}
    if address:
        addresses.add(ipaddress.ip_address(address))
    try:
        _, page = _load(page_path)
        names = page.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        good = _still_good(page) and addresses <= set(names.get_values_for_type(x509.IPAddress))
    except (OSError, ValueError):
        good = False
    if not good:
        key, now = ec.generate_private_key(ec.SECP256R1()), datetime.now(timezone.utc)
        alternatives = [x509.IPAddress(a) for a in sorted(addresses)]
        alternatives += [x509.DNSName(n) for n in ("localhost", host, f"{host}.local")]
        page = (
            x509.CertificateBuilder().subject_name(_name("VisionMate")).issuer_name(ca.subject)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(days=1)).not_valid_after(now + timedelta(days=396))
            .add_extension(x509.SubjectAlternativeName(alternatives), critical=False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()),
                           critical=False)
            .sign(ca_key, hashes.SHA256()))
        _save(page_path, key, page)
    return page_path.with_suffix(".crt"), page_path.with_suffix(".key"), ca_path.with_suffix(".crt")
