"""Suíte de verificação por camadas do projeto FluxSUS.

Execução na raiz do repositório:
    venv/bin/python tests/verificar_camadas.py
"""
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "app"))


def _ok(msg):
    print(f"  [OK] {msg}")


def camada_1_dados_e_vazamento():
    print("\n=== Camada 1: Dados e Prevenção de Vazamento ===")
    import pandas as pd
    import previsao as pv

    for arq in ("internacoes_tratado.csv", "inmet_uf_mensal.csv", "aih_municipio_tratado.csv"):
        caminho = RAIZ / "data" / "processed" / arq
        assert caminho.exists(), f"Arquivo ausente: {caminho}"
    _ok("CSVs processados presentes em data/processed/")

    raw_diff = subprocess.run(
        ["git", "diff", "--name-only", "--", "data/raw/"],
        cwd=RAIZ, capture_output=True, text=True, check=True,
    )
    assert not raw_diff.stdout.strip(), f"data/raw foi modificado: {raw_diff.stdout}"
    _ok("data/raw/ intacto")

    df = pv.carregar_dados()
    assert df["codigo_uf"].nunique() == 27, "Esperadas 27 UFs"
    _ok("27 UFs carregadas em pv.carregar_dados()")

    uf_eval = pv.avaliacao_holdout_por_uf(df)
    assert len(uf_eval) == 27, f"Esperadas 27 UFs na avaliação, obtido {len(uf_eval)}"
    cols_num = [
        "media_mensal", "volatilidade_pct", "amplitude_sazonal_pp",
        "mae_clima", "rmse_clima", "mape_clima", "mae_ref_sazonal",
    ]
    assert not uf_eval[cols_num].isna().any().any(), "NaN encontrado nas métricas por UF"
    _ok("avaliacao_holdout_por_uf retorna 27 UFs sem NaN")

    cal_df = pv.avaliacao_calendario_mensal(df)
    assert len(cal_df) == 12, f"Esperados 12 meses no calendário, obtido {len(cal_df)}"
    assert not cal_df[["indice_sazonal_pct", "mae_clima", "mae_ref_sazonal"]].isna().any().any()
    _ok("avaliacao_calendario_mensal retorna 12 meses sem NaN")

    # Teste de invariância contra vazamento: perturbar o futuro (>= 2024) não pode alterar fatores/normais de treino
    df_pert = df.copy()
    mask_futuro = df_pert["data"] >= pv.CORTE_BACKTEST
    df_pert.loc[mask_futuro, "valor"] = df_pert.loc[mask_futuro, "valor"] * 3.0
    df_pert.loc[mask_futuro, "temp_min_media"] = df_pert.loc[mask_futuro, "temp_min_media"] + 15.0

    f1, _ = pv.calcular_fatores_sazonais(df[df["data"] < pv.CORTE_BACKTEST])
    f2, _ = pv.calcular_fatores_sazonais(df_pert[df_pert["data"] < pv.CORTE_BACKTEST])
    assert (f1 - f2).abs().max() < 1e-12, "Vazamento detectado nos fatores sazonais"

    n1, _ = pv.obter_normais_climaticas(df, df_ref=df[df["data"] < pv.CORTE_BACKTEST])
    n2, _ = pv.obter_normais_climaticas(df_pert, df_ref=df_pert[df_pert["data"] < pv.CORTE_BACKTEST])
    assert (n1["temp_min_norm"] - n2["temp_min_norm"]).abs().max() < 1e-12, "Vazamento detectado nas normais climáticas"
    _ok("Invariância anti-vazamento verificada (perturbação futura não altera referências de treino)")


def camada_2_criterios_notebook():
    print("\n=== Camada 2: Critérios do Parecer no Notebook ===")
    nb_path = RAIZ / "src" / "models" / "regressao.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 15, "Número inesperado de células de código"
    for i, c in enumerate(code_cells):
        assert c.get("execution_count") is not None, f"Célula de código {i} não executada"
        for o in c.get("outputs", []):
            assert o.get("output_type") != "error", f"Erro na saída da célula {i}: {o.get('evalue')}"
    _ok(f"Todas as {len(code_cells)} células de código executadas com 0 erros")

    texto_total = []
    for c in nb["cells"]:
        texto_total.append("".join(c.get("source", [])))
        for o in c.get("outputs", []):
            if o.get("output_type") == "stream":
                texto_total.append("".join(o.get("text", [])))
            elif o.get("output_type") in ("execute_result", "display_data"):
                tp = o.get("data", {}).get("text/plain")
                if tp:
                    texto_total.append("".join(tp))
    blob = "\n".join(texto_total)

    marcadores = [
        "Referência sazonal explícita",
        "Random Forest",
        "Gradient Boosting",
        "MAE (CV)",
        "Calendário",
        "Grupo A",
        "Grupo B",
        "Roraima",
        "São Paulo",
        "Modelo escolhido exclusivamente pela validação cruzada: Ridge Proporcional + Ref. Sazonal",
        "25/27",
        "27/27",
    ]
    for m in marcadores:
        assert m in blob, f"Marcador obrigatório ausente no notebook: {m}"
    _ok("Todos os critérios do parecer do professor estão presentes e executados no notebook")


def camada_3_streamlit_apptest():
    print("\n=== Camada 3: Dashboard Streamlit (AppTest) ===")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(RAIZ / "app" / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception, f"Exceção no carregamento padrão (São Paulo): {at.exception}"
    _ok("AppTest padrão (São Paulo): 0 exceções")

    for territorio in ("Brasil (Todos os estados)", "Roraima", "Rio Grande do Sul"):
        at.sidebar.selectbox[0].select(territorio).run()
        assert not at.exception, f"Exceção ao selecionar {territorio}: {at.exception}"
        _ok(f"AppTest território '{territorio}': 0 exceções")

    at.sidebar.select_slider[0].set_value(2018).run()
    assert not at.exception, f"Exceção ao ajustar slider para 2018: {at.exception}"
    _ok("AppTest filtro temporal 'Histórico a partir de' = 2018: 0 exceções")


def camada_4_integridade_e_higiene():
    print("\n=== Camada 4: Integridade, Sintaxe e Higiene Pública ===")
    py_files = [
        p for p in RAIZ.rglob("*.py")
        if "venv" not in p.parts and ".git" not in p.parts and "__pycache__" not in p.parts
    ]
    for p in py_files:
        src = p.read_text(encoding="utf-8")
        ast.parse(src, filename=str(p))
    _ok(f"ast.parse aprovado em {len(py_files)} arquivos .py")

    ipynb_files = [p for p in RAIZ.rglob("*.ipynb") if "venv" not in p.parts and ".ipynb_checkpoints" not in p.parts]
    for p in ipynb_files:
        json.loads(p.read_text(encoding="utf-8"))
    _ok(f"JSON válido em {len(ipynb_files)} notebooks .ipynb")

    alvos_higiene = [
        RAIZ / "app" / "previsao.py",
        RAIZ / "app" / "app.py",
        RAIZ / "src" / "models" / "regressao.ipynb",
        RAIZ / "tests" / "verificar_camadas.py",
        RAIZ / "README.md",
        RAIZ / "docs" / "contexto.md",
        RAIZ / "docs" / "relatorio_arquivos_projeto.md",
        RAIZ / "agents.md",
    ]
    padroes_proibidos = [
        ("/mnt/" + "c/", "caminho Windows mnt-c"),
        (r"\\\\wsl\." + "localhost", "caminho UNC wsl"),
        ("ghp_" + r"[A-Za-z0-9]{20,}", "token GitHub"),
        ("sk-" + r"[A-Za-z0-9]{20,}", "chave API"),
    ]
    for p in alvos_higiene:
        raw_bytes = p.read_bytes()
        assert not raw_bytes.startswith(b"\xef\xbb\xbf"), f"BOM UTF-8 encontrado em {p}"
        assert b"\r\n" not in raw_bytes, f"CRLF encontrado em {p}"
        texto = raw_bytes.decode("utf-8")
        for pat, desc in padroes_proibidos:
            assert not re.search(pat, texto), f"Possível vazamento ({desc}) em {p}"
    _ok("Encoding UTF-8 sem BOM, LF e zero segredos/PII verificados")

    # Verifica ausência de travessões de IA nos arquivos novos/refatorados
    for p in (RAIZ / "tests" / "verificar_camadas.py", RAIZ / "src" / "models" / "regressao.ipynb", RAIZ / "app" / "previsao.py", RAIZ / "app" / "app.py"):
        texto = p.read_text(encoding="utf-8")
        assert "\u2014" not in texto and "\u2013" not in texto, f"Travessão longo/meia-risca encontrado em {p}"
    _ok("Conformidade de escrita natural (sem travessões de IA) nos arquivos atualizados")

    # Valida links relativos em README.md
    readme = (RAIZ / "README.md").read_text(encoding="utf-8")
    for match in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", readme):
        alvo = match.group(1)
        if alvo.startswith(("http://", "https://", "#")):
            continue
        assert (RAIZ / alvo).exists(), f"Link quebrado em README.md: {alvo}"
    _ok("Todos os links relativos de README.md existem no disco")


def camada_5_prontidao_git():
    print("\n=== Camada 5: Prontidão Git ===")
    branch = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=RAIZ, capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert branch == "main", f"Branch esperada 'main', atual '{branch}'"

    subprocess.run(
        ["git", "merge-base", "--is-ancestor", "upstream/main", "HEAD"],
        cwd=RAIZ, check=True,
    )
    _ok("Branch 'main' contém todos os commits de upstream/main")


if __name__ == "__main__":
    camada_1_dados_e_vazamento()
    camada_2_criterios_notebook()
    camada_3_streamlit_apptest()
    camada_4_integridade_e_higiene()
    camada_5_prontidao_git()
    print("\nTODAS AS 5 CAMADAS DE VERIFICAÇÃO PASSARAM COM SUCESSO.")
