#!/usr/bin/env python3
"""Executa 24 casos contra fileops.py de um checkout BraidLM.

Uso: python test_fileops_24.py --repo /caminho/para/BraidLM2
O módulo é importado diretamente do checkout informado. A pasta de backup é
redirecionada para um diretório temporário; nenhum arquivo do projeto é alterado.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def eol_profile(raw: bytes) -> tuple[int, int]:
    crlf = raw.count(b"\r\n")
    lf_only = raw.count(b"\n") - crlf
    return crlf, lf_only


def make_text(target_bytes: int, eol: str, trailing: bool) -> str:
    line = "linha de teste: ação, revisão, memória e contexto xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
    lines = [line]
    while len((eol.join(lines) + (eol if trailing else "")).encode("utf-8")) < target_bytes:
        lines.append(line)
    text = eol.join(lines)
    return text + (eol if trailing else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]), help="diretório do checkout BraidLM")
    ap.add_argument("--csv", default=str(Path(__file__).resolve().parent / "results" / "fileops_matrix_results.csv"))
    args = ap.parse_args()
    repo = Path(args.repo).resolve()
    module_path = repo / "fileops.py"
    settings_path = repo / "settings.py"
    if not module_path.is_file() or not settings_path.is_file():
        raise SystemExit("O diretório informado precisa conter fileops.py e settings.py.")

    sys.path.insert(0, str(repo))
    import settings  # import do próprio checkout

    with tempfile.TemporaryDirectory(prefix="braidlm_fileops_test_") as td:
        root = Path(td)
        backup_dir = root / "backups"
        backup_dir.mkdir()
        settings.subdir = lambda name: (backup_dir if name == "backups" else root / name)

        spec = importlib.util.spec_from_file_location("braidlm_fileops_tested", module_path)
        if spec is None or spec.loader is None:
            raise SystemExit("Não foi possível importar fileops.py.")
        fileops = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fileops)
        # Garante que o módulo use o settings já redirecionado ao diretório temporário.
        fileops.settings = settings

        fixtures = root / "fixtures"
        fixtures.mkdir()
        rows = []
        case_id = 0
        for size_name, target in (("pequeno", 256), ("medio", 4096), ("grande", 65536)):
            for encoding, codec in (("UTF-8", "utf-8"), ("CP1252", "cp1252")):
                for eol_name, eol in (("LF", "\n"), ("CRLF", "\r\n")):
                    for trailing in (False, True):
                        case_id += 1
                        name = f"caso_{case_id:02d}_{size_name}_{encoding}_{eol_name}.txt"
                        path = fixtures / name
                        original = make_text(target, eol, trailing).encode(codec)
                        path.write_bytes(original)
                        original_hash = sha256(original)

                        decoded, _ = fileops.read_text_exact(str(path))
                        proposed = decoded + "\nALTERACAO_CONTROLADA"
                        backup = fileops.apply_with_backup(str(path), proposed)
                        applied = path.read_bytes()
                        backup_ok = sha256(Path(backup).read_bytes()) == original_hash
                        crlf_count, lf_only_count = eol_profile(applied)
                        eol_ok = (lf_only_count > 0 and crlf_count == 0) if eol_name == "LF" else (crlf_count > 0 and lf_only_count == 0)
                        trailing_ok = applied.endswith(b"\n") == trailing
                        try:
                            applied.decode("utf-8")
                            utf8_ok = True
                        except UnicodeDecodeError:
                            utf8_ok = False

                        fileops.undo(str(path), str(backup))
                        restored_ok = sha256(path.read_bytes()) == original_hash
                        rows.append({
                            "caso": case_id,
                            "faixa_tamanho": size_name,
                            "bytes_originais": len(original),
                            "codificacao_original": encoding,
                            "quebra_original": eol_name,
                            "quebra_final_original": "sim" if trailing else "nao",
                            "backup_sha256_igual": backup_ok,
                            "quebra_de_linha_preservada_apos_aplicar": eol_ok,
                            "quebra_final_preservada_apos_aplicar": trailing_ok,
                            "arquivo_aplicado_decodifica_utf8": utf8_ok,
                            "restauracao_sha256_igual": restored_ok,
                        })

        output = Path(args.csv).resolve()
        with output.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    metrics = {
        "casos": len(rows),
        "backup_sha256": sum(r["backup_sha256_igual"] for r in rows),
        "quebra_de_linha": sum(r["quebra_de_linha_preservada_apos_aplicar"] for r in rows),
        "quebra_final": sum(r["quebra_final_preservada_apos_aplicar"] for r in rows),
        "utf8_apos_aplicar": sum(r["arquivo_aplicado_decodifica_utf8"] for r in rows),
        "restauracao_sha256": sum(r["restauracao_sha256_igual"] for r in rows),
    }
    print("RESULTADOS DO ENSAIO ISOLADO fileops.py")
    for key, value in metrics.items():
        print(f"{key}: {value}/{len(rows)}" if key != "casos" else f"{key}: {value}")
    print(f"CSV: {output}")
    assert all(value == 24 for key, value in metrics.items() if key != "casos")


if __name__ == "__main__":
    main()
