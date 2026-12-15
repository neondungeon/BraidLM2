# Registro da execução dos testes adicionais

## Ambiente usado

- Python 3.13
- pytest 9.0.2
- Linux x86_64, execução Qt em modo offscreen
- Checkout-base: `7d75389297ac98532bb71a3a8b943d939f6f8296`
- Alterações de código: `context_guard.py`, `hardware.py`, `tests/test_amd.py` e `tests/test_core.py` (revisão I3 previamente preparada)

## Resultados efetivamente executados

| Conjunto | Resultado | Observação |
|---|---:|---|
| Suíte original (`tests/`) compatível com o ambiente | 77 aprovados, 3 excluídos | Os três excluídos acessam PySide6 |
| Cópia espelhada + testes adicionais | 90 aprovados, 3 excluídos | Inclui a suíte original espelhada e 13 testes suplementares |
| Execução combinada (`tests/` + `additional tests/`) | 167 aprovados, 6 excluídos | Suíte original e cópia espelhada foram executadas juntas; os casos espelhados são repetições intencionais para comprovar a cópia |
| Testes suplementares isolados | 13 aprovados | Hardware I3, perfil N4020, fallback KV e estatísticas SD-Turbo |
| Matriz de `fileops.py` | 24/24 aprovados | Backup e restauração SHA-256, quebras de linha e quebra final |

Os três testes de função excluídos por dependência de PySide6 são os testes de
worker/imagem que criam objetos Qt. Além disso, a coleta integral da cópia da
suíte mostra que três módulos não podem ser importados neste ambiente porque
as dependências não estão instaladas: `PySide6` (`test_continue` e `test_ui`)
e `keyring` (`test_secrets`). Esses módulos e testes permanecem incluídos na
pasta para execução completa no ambiente de desenvolvimento com `requirements.txt`.

A tentativa de instalação dessas dependências não foi possível porque este
ambiente de execução não tem acesso à rede. Portanto, não se declara que os
testes Qt e `keyring` foram executados aqui.

## Saídas brutas

- `results/original_suite_supported_subset.log`
- `results/full_supported_subset.log`
- `results/additional_pytest.log`
- `results/full_collection_attempt.log`
- `results/fileops_24.log`
- `results/fileops_matrix_results.csv`
- `results/I3_source_changes.patch`

## Interpretação dos testes

Os testes de GPU utilizam respostas simuladas de driver e árvores `sysfs`
temporárias para testar a lógica; não representam uma medição física adicional.
O perfil do Celeron N4020 é uma simulação determinística do classificador. O
benchmark SD-Turbo é conferido a partir dos tempos brutos já registrados; o
relatório original mostra duas casas decimais e, por isso, o verificador admite
uma tolerância de arredondamento de até 0,06 nas estatísticas derivadas. O teste
`fileops.py` executa as rotinas reais do checkout em arquivos temporários.
