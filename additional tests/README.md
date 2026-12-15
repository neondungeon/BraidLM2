# Testes adicionais do BraidLM

Esta pasta reúne (1) uma cópia integral dos testes e auxiliares da suíte do
repositório, em `source_suite/`, com nomes de módulos prefixados para evitar
conflitos de importação; e (2) os testes suplementares preparados durante a
revisão do TCC. A suíte original permanece intacta em `../tests/`.

## Conteúdo

- `source_suite/`: cópia de `tests/` no estado deste checkout, incluindo
  `conftest.py`, `mock_servers.py` e todos os seis módulos de teste.
- `run_fileops_24.py`: executa 24 cenários diretamente contra o `fileops.py`
  deste checkout, cobrindo três tamanhos, UTF-8/CP1252, LF/CRLF e quebra final.
  Verifica SHA-256 do backup e da restauração, além da preservação de linhas.
- `test_i3_hardware.py`: regressões para orçamento de VRAM livre, fallback de
  capacidade nominal, NVIDIA `nvidia-smi` e AMD `sysfs`.
- `test_n4020_profile.py`: verifica deterministicamente a classificação de
  modelos no perfil de 8 GB do Celeron N4020. Não carrega modelos fisicamente.
- `test_kv_fallback.py`: reproduz a comparação das seis variantes Qwen2.5
  usando a função `fallback_kv_per_token` do código.
- `test_sd_turbo_benchmark.py`: recalcula média, mediana, desvio-padrão amostral,
  mínimo, máximo, IFI-10 e vazão a partir das cinco medições brutas por ambiente
  e configuração de passos.
- `data/`: dados de entrada e tabelas de referência usados pelos testes.
- `results/`: saída do teste de 24 casos e logs de execução.

## Execução no Windows (PowerShell)

A maneira mais simples é dar duplo clique em `run_all_tests.bat`. O arquivo abre
o PowerShell, chama `run_all_tests.ps1` com a política de execução restrita a
essa chamada e mantém a janela aberta até você pressionar Enter. Assim, a saída
e eventuais erros não desaparecem quando a execução termina.

Também é possível abrir o PowerShell na raiz de `BraidLM` e executar:

```powershell
& ".\additional tests\run_all_tests.ps1"
```

O script localiza a raiz do repositório pelo caminho do próprio arquivo; ele não
depende do diretório de trabalho atual. Procura primeiro o Python ativo no PATH
(incluindo ambientes virtuais) e, se não existir, tenta `py.exe`. A saída completa
é registrada em `additional tests/results/run_all_tests_*.log`.

Antes da primeira execução, instale as dependências na mesma instalação Python
que será usada para os testes:

```powershell
python -m pip install -r requirements.txt
python -m pip install pytest
```

O pytest executa a suíte espelhada em `source_suite/` e os testes suplementares.
Em seguida, o script executa a matriz de 24 operações de arquivo e grava
`results/fileops_matrix_results.csv`. Se houver dependências ausentes, os erros
serão exibidos e registrados no arquivo de log.

## Execução no Linux/macOS

```bash
python -m pip install -r requirements.txt
python -m pip install pytest
QT_QPA_PLATFORM=offscreen python -m pytest -q "additional tests"
python "additional tests/run_fileops_24.py" --repo .
```

## Interpretação

Os testes de hardware usam dados determinísticos e árvores `sysfs` temporárias;
eles verificam a lógica de leitura e classificação, não substituem execução em
GPU física. O perfil N4020 é uma simulação determinística. O benchmark SD-Turbo
é verificado contra os cinco tempos brutos registrados no arquivo de dados.
O teste de arquivos opera no `fileops.py` deste checkout e grava seus próprios
resultados em uma pasta temporária, sem modificar arquivos do projeto.

A suíte Qt e os testes com `keyring` exigem as dependências de `requirements.txt`.
Se essas dependências não estiverem disponíveis, os módulos correspondentes não
poderão ser coletados/executados. Consulte `RESULTADOS_DA_EXECUCAO.md` para ver
exatamente o que foi executado neste ambiente e quais itens ficaram bloqueados.
O verificador de SD-Turbo admite tolerância de arredondamento porque os tempos
brutos publicados têm duas casas decimais.

## Diagnóstico do inicializador do Windows

Não execute `run_all_tests.ps1` por duplo clique diretamente: dependendo da
configuração do Windows, arquivos `.ps1` podem abrir em um editor ou a janela do
PowerShell pode fechar ao terminar. Use `run_all_tests.bat` para iniciar a suíte
com a janela visível e permanecer até a confirmação do usuário.
