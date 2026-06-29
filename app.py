# ============================================================
# PREVISOR DE DEMANDA SEMANAL
# Autor: Projeto Acadêmico
# Tecnologias: Python + Streamlit
# Objetivo: Realizar previsões simples de demanda semanal
#
# VERSÃO 3 — Melhorias de interface (sem alterar nenhum cálculo):
#   - Título e subtítulo com hierarquia visual mais clara
#   - Texto introdutório reduzido e objetivo
#   - Seções separadas com st.divider() e cabeçalhos consistentes
#   - Indicadores agrupados em "cartão" visual, responsivos no celular
#   - Gráfico com cores de maior contraste e título mais descritivo
#   - Avisos reorganizados por prioridade visual (crítico > informativo)
#   - Layout testado para boa leitura em tela estreita (mobile)
#   - Paleta de cores reduzida e consistente; menos emojis soltos
#
# A lógica de previsão, MAE por backtesting e checagem de negativos
# é EXATAMENTE A MESMA da versão anterior — nenhuma fórmula foi
# alterada neste prompt.
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# ============================================================
# CONFIGURAÇÃO DA PÁGINA
# ============================================================

st.set_page_config(
    page_title="Previsor de Demanda Semanal",
    page_icon="📈",
    layout="wide"
)

# ============================================================
# ESTILO VISUAL (CSS leve, só para consistência e legibilidade)
# ============================================================
# Paleta usada em todo o app:
#   Azul principal (histórico/identidade): #1F4E79
#   Laranja (previsão/destaque):           #E07B39
#   Cinza neutro (texto secundário):       #5A5A5A
#   Fundo de cartão:                       #F5F7FA

st.markdown(
    """
    <style>
    /* Reduz espaço excessivo no topo da página */
    .block-container {
        padding-top: 2rem;
    }

    /* Cartão visual para agrupar indicadores */
    div[data-testid="stMetric"] {
        background-color: #F5F7FA;
        border: 1px solid #E2E6EB;
        border-radius: 8px;
        padding: 0.8rem 0.6rem;
    }

    /* Garante que métricas quebrem bem em telas estreitas */
    div[data-testid="stMetric"] label {
        font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ============================================================
# TÍTULO E INTRODUÇÃO
# ============================================================

st.title("📈 Previsor de Demanda Semanal")
st.caption("Ferramenta de apoio à decisão em Administração da Produção")

st.markdown(
    "Informe o histórico semanal de um produto e compare métodos de "
    "previsão de demanda estudados em Administração da Produção."
)

st.divider()

# ============================================================
# SEÇÃO 1 — DADOS DE ENTRADA
# ============================================================

st.header("1. Dados de Entrada")

col_input_1, col_input_2 = st.columns([1, 1])

with col_input_1:
    nome_produto = st.text_input(
        "Nome do Produto",
        placeholder="Ex.: Caneta Azul"
    )

    semanas_prever = st.number_input(
        "Semanas futuras a prever",
        min_value=1,
        max_value=52,
        value=4
    )

with col_input_2:
    metodo = st.selectbox(
        "Método de previsão",
        [
            "Método Ingênuo (Naive)",
            "Média Móvel Simples",
            "Média Móvel Ponderada",
            "Suavização Exponencial Simples",
            "Regressão Linear Simples"
        ]
    )

demanda_texto = st.text_area(
    "Demandas históricas semanais (separadas por vírgula)",
    placeholder="Ex.: 100,120,130,125,140,150",
    height=80
)

# --- NOVO: campo de estoque atual, sempre visível junto às entradas ---
# Fica fora do bloco "Gerar Previsão" porque é um dado independente
# da previsão (o usuário já sabe esse número antes de calcular nada).
estoque_atual = st.number_input(
    "Estoque atual do produto (opcional)",
    min_value=0.0,
    value=0.0,
    step=1.0,
    help="Informe quantas unidades você tem em estoque hoje para "
         "calcular a quantidade recomendada de reposição."
)

gerar_clicado = st.button("Gerar Previsão", type="primary", use_container_width=True)

# NOVO: usa st.session_state para que o resultado da previsão continue
# disponível mesmo após o usuário clicar em outro botão (como o de
# "Gerar Recomendação Gerencial" na Seção 10), já que no Streamlit
# cada clique reroda o script inteiro e o estado de um st.button()
# isolado não persiste entre reruns causados por OUTROS botões.
if gerar_clicado:
    st.session_state["previsao_gerada"] = True
    # Reseta a recomendação gerencial anterior, para evitar exibir uma
    # recomendação calculada sobre dados/método antigos quando o usuário
    # gera uma nova previsão.
    st.session_state["recomendacao_gerada"] = False

gerar = st.session_state.get("previsao_gerada", False)

st.divider()

# ============================================================
# FUNÇÕES DE PREVISÃO (lógica idêntica à versão anterior)
# ============================================================

def metodo_ingenuo(dados, semanas):
    """
    Previsão ingênua (naive): assume que a próxima semana
    será igual ao último valor observado.
    """
    ultimo_valor = dados[-1]
    previsoes = [round(ultimo_valor, 2)] * semanas
    return previsoes


def media_movel_simples(dados, semanas, janela=3):
    """
    Calcula previsão usando média móvel simples.

    LIMITAÇÃO CONHECIDA: como a previsão de uma semana futura
    é usada como dado de entrada para prever a semana seguinte,
    a curva tende a "achatar" (estabilizar) rapidamente quando
    se prevê vários períodos adiante.
    """
    previsoes = []
    serie = list(dados)

    for _ in range(semanas):
        if len(serie) >= janela:
            previsao = np.mean(serie[-janela:])
        else:
            previsao = np.mean(serie)

        previsoes.append(round(previsao, 2))
        serie.append(previsao)

    return previsoes


def media_movel_ponderada(dados, semanas, pesos=(0.5, 0.3, 0.2)):
    """
    Calcula previsão usando média móvel ponderada.
    Pesos padrão: 0.5 (semana mais recente), 0.3, 0.2.
    """
    janela = len(pesos)
    previsoes = []
    serie = list(dados)

    for _ in range(semanas):
        if len(serie) >= janela:
            ultimos = serie[-janela:]
            previsao = sum(p * v for p, v in zip(pesos, ultimos))
        else:
            disponiveis = serie
            pesos_ajustados = np.array(pesos[:len(disponiveis)])
            pesos_ajustados = pesos_ajustados / pesos_ajustados.sum()
            previsao = sum(p * v for p, v in zip(pesos_ajustados, disponiveis))

        previsoes.append(round(previsao, 2))
        serie.append(previsao)

    return previsoes


def suavizacao_exponencial(dados, semanas, alpha=0.3):
    """
    Calcula previsão usando suavização exponencial simples.

    LIMITAÇÃO CONHECIDA: a SES sempre gera um único valor de
    previsão, repetido para todos os períodos futuros solicitados.
    """
    previsao = dados[0]

    for valor in dados[1:]:
        previsao = previsao + alpha * (valor - previsao)

    previsoes = [round(previsao, 2)] * semanas

    return previsoes


def regressao_linear(dados, semanas):
    """
    Calcula previsão utilizando regressão linear simples.
    """
    x = np.arange(len(dados)).reshape(-1, 1)
    y = np.array(dados)

    modelo = LinearRegression()
    modelo.fit(x, y)

    x_futuro = np.arange(
        len(dados),
        len(dados) + semanas
    ).reshape(-1, 1)

    previsoes = modelo.predict(x_futuro)
    previsoes = np.round(previsoes, 2)

    return previsoes


def aplicar_checagem_negativos(previsoes):
    """
    Verifica se há valores negativos nas previsões e os trunca
    para zero. Retorna a lista corrigida e um booleano indicando
    se houve correção.
    """
    previsoes_array = np.array(previsoes, dtype=float)
    houve_negativo = bool(np.any(previsoes_array < 0))

    if houve_negativo:
        previsoes_array = np.clip(previsoes_array, 0, None)

    return list(np.round(previsoes_array, 2)), houve_negativo


# ============================================================
# CÁLCULO DE ERRO MÉDIO (MAE) — BACKTESTING DO MÉTODO ESCOLHIDO
# ============================================================

def calcular_mae_backtesting(dados, metodo_nome):
    """
    Calcula o MAE usando o PRÓPRIO método de previsão escolhido
    pelo usuário, via backtesting 1 passo à frente.
    """
    minimo_pontos = 4

    if len(dados) < minimo_pontos:
        return None

    erros = []
    inicio_teste = 3

    for i in range(inicio_teste, len(dados)):
        historico_parcial = dados[:i]
        valor_real = dados[i]

        try:
            if metodo_nome == "Método Ingênuo (Naive)":
                previsao_1passo = metodo_ingenuo(historico_parcial, 1)[0]

            elif metodo_nome == "Média Móvel Simples":
                previsao_1passo = media_movel_simples(historico_parcial, 1)[0]

            elif metodo_nome == "Média Móvel Ponderada":
                previsao_1passo = media_movel_ponderada(historico_parcial, 1)[0]

            elif metodo_nome == "Suavização Exponencial Simples":
                previsao_1passo = suavizacao_exponencial(historico_parcial, 1)[0]

            else:
                previsao_1passo = regressao_linear(historico_parcial, 1)[0]

            erro = abs(valor_real - previsao_1passo)
            erros.append(erro)

        except Exception:
            continue

    if len(erros) == 0:
        return None

    return round(np.mean(erros), 2)


# ============================================================
# NOVO: CÁLCULO DE ESTOQUE RECOMENDADO
# ============================================================
# Fórmula usada (padrão de Administração da Produção):
#   Estoque de Segurança = z * desvio_padrão_historico
#   Estoque Recomendado  = soma da demanda prevista + Estoque de Segurança
#
# O fator "z" representa o nível de serviço desejado (aqui fixo em
# z = 1,0, equivalente a aproximadamente 84% de nível de serviço,
# uma escolha simples e didática para não exigir tabela normal
# do usuário). O desvio padrão é calculado sobre o histórico
# informado, refletindo a variabilidade real da demanda do produto.

def calcular_estoque_recomendado(dados, previsoes, z=1.0):
    """
    Calcula o estoque recomendado para cobrir a demanda prevista
    mais uma margem de segurança baseada na variabilidade histórica.

    Retorna um dicionário com os componentes do cálculo, para
    permitir exibição detalhada na interface.
    """
    desvio_padrao = np.std(dados, ddof=1) if len(dados) > 1 else 0.0
    estoque_seguranca = round(z * desvio_padrao, 2)

    demanda_prevista_total = round(float(np.sum(previsoes)), 2)
    estoque_recomendado = round(demanda_prevista_total + estoque_seguranca, 2)

    return {
        "desvio_padrao": round(desvio_padrao, 2),
        "estoque_seguranca": estoque_seguranca,
        "demanda_prevista_total": demanda_prevista_total,
        "estoque_recomendado": estoque_recomendado,
    }


def avaliar_situacao_estoque(estoque_atual, estoque_recomendado, tolerancia=0.10):
    """
    Compara o estoque atual informado pelo usuário com o estoque
    recomendado e classifica a situação como falta, equilíbrio
    ou excesso, usando uma margem de tolerância de 10% (mesmo
    padrão de sensibilidade já usado na interpretação gerencial
    de crescimento/queda de demanda, para manter consistência).

    Retorna a quantidade de reposição sugerida (nunca negativa)
    e uma mensagem classificando a situação.
    """
    diferenca = estoque_atual - estoque_recomendado
    limite_superior = estoque_recomendado * (1 + tolerancia)
    limite_inferior = estoque_recomendado * (1 - tolerancia)

    quantidade_reposicao = max(0.0, round(estoque_recomendado - estoque_atual, 2))

    if estoque_atual < limite_inferior:
        situacao = "falta"
        mensagem = (
            f"🔴 **Falta de estoque.** O estoque atual ({estoque_atual:.2f}) "
            f"está abaixo do recomendado ({estoque_recomendado:.2f}). "
            f"Reposição sugerida: **{quantidade_reposicao:.2f} unidades**."
        )
    elif estoque_atual > limite_superior:
        situacao = "excesso"
        mensagem = (
            f"🟡 **Excesso de estoque.** O estoque atual ({estoque_atual:.2f}) "
            f"está acima do recomendado ({estoque_recomendado:.2f}). "
            "Considere postergar novas compras ou reposições."
        )
    else:
        situacao = "equilibrio"
        mensagem = (
            f"🟢 **Estoque em equilíbrio.** O estoque atual ({estoque_atual:.2f}) "
            f"está alinhado com o recomendado ({estoque_recomendado:.2f})."
        )

    return situacao, mensagem, quantidade_reposicao


# ============================================================
# NOVO: ANÁLISE DE SAZONALIDADE (picos e vales do histórico)
# ============================================================
# Abordagem escolhida: identificação visual de picos e vales no
# próprio histórico informado, sem assumir um comprimento de ciclo
# sazonal fixo (já que o app não tem garantia sobre quantas semanas
# formam um "ciclo" para cada produto). Isso evita conclusões
# estatísticas não sustentadas por poucos dados.

def analisar_sazonalidade(dados):
    """
    Identifica a semana de maior e menor demanda no histórico,
    além de pontos de pico e vale local (valores maiores ou
    menores que os dois vizinhos imediatos).

    Um "pico local" é uma semana com demanda maior que a semana
    anterior e a seguinte; um "vale local" é o oposto. Isso ajuda
    a visualizar variações dentro do próprio histórico, sem
    assumir um padrão cíclico fixo.
    """
    semanas = list(range(1, len(dados) + 1))

    indice_maior = int(np.argmax(dados))
    indice_menor = int(np.argmin(dados))

    picos_locais = []
    vales_locais = []

    for i in range(1, len(dados) - 1):
        if dados[i] > dados[i - 1] and dados[i] > dados[i + 1]:
            picos_locais.append(semanas[i])
        elif dados[i] < dados[i - 1] and dados[i] < dados[i + 1]:
            vales_locais.append(semanas[i])

    return {
        "semana_maior_demanda": semanas[indice_maior],
        "valor_maior_demanda": dados[indice_maior],
        "semana_menor_demanda": semanas[indice_menor],
        "valor_menor_demanda": dados[indice_menor],
        "picos_locais": picos_locais,
        "vales_locais": vales_locais,
    }


def interpretar_sazonalidade(analise, dados):
    """
    Gera uma interpretação automática em texto simples sobre os
    padrões identificados no histórico, para apoiar a tomada de
    decisão sem exigir leitura técnica do gráfico.
    """
    coef_variacao = (
        (np.std(dados, ddof=1) / np.mean(dados)) * 100
        if len(dados) > 1 and np.mean(dados) != 0
        else 0.0
    )

    texto = (
        f"O maior valor de demanda do histórico ocorreu na semana "
        f"{analise['semana_maior_demanda']} ({analise['valor_maior_demanda']:.2f} "
        f"unidades), e o menor ocorreu na semana {analise['semana_menor_demanda']} "
        f"({analise['valor_menor_demanda']:.2f} unidades). "
    )

    num_variacoes = len(analise["picos_locais"]) + len(analise["vales_locais"])

    if num_variacoes == 0:
        texto += (
            "Não foram identificadas oscilações locais relevantes: a "
            "demanda variou de forma relativamente contínua, sem picos "
            "ou vales destacados dentro do período informado."
        )
    else:
        texto += (
            f"Foram identificados {len(analise['picos_locais'])} pico(s) e "
            f"{len(analise['vales_locais'])} vale(s) ao longo do histórico, "
            "indicando oscilações que podem estar relacionadas a fatores "
            "sazonais, promocionais ou de mercado."
        )

    if coef_variacao > 25:
        texto += (
            f" O coeficiente de variação é alto ({coef_variacao:.1f}%), "
            "sugerindo uma demanda bastante instável — vale investigar "
            "as causas dessas oscilações antes de planejar produção ou "
            "compras com base apenas na média."
        )
    elif coef_variacao > 0:
        texto += (
            f" O coeficiente de variação é de {coef_variacao:.1f}%, "
            "indicando um nível moderado a baixo de variação em torno "
            "da média histórica."
        )

    return texto


# ============================================================
# INTERPRETAÇÃO GERENCIAL
# ============================================================

def interpretar(previsoes, historico):
    media_historica = np.mean(historico)
    media_prevista = np.mean(previsoes)

    if media_prevista > media_historica * 1.10:
        return (
            "📈 A previsão indica crescimento da demanda. "
            "Considere aumentar estoque e capacidade produtiva."
        )

    elif media_prevista < media_historica * 0.90:
        return (
            "📉 A previsão indica redução da demanda. "
            "Avalie estoques e compras futuras."
        )

    else:
        return (
            "➡️ A previsão indica estabilidade da demanda. "
            "Mantenha o planejamento atual."
        )


# ============================================================
# NOTAS EXPLICATIVAS POR MÉTODO
# ============================================================

def nota_explicativa(metodo_nome):
    notas = {
        "Método Ingênuo (Naive)": (
            "O método ingênuo repete o último valor observado para todas "
            "as semanas futuras. Serve como referência mínima de comparação "
            "para os demais métodos."
        ),
        "Média Móvel Simples": (
            "Como a previsão de uma semana é usada para calcular a previsão "
            "da semana seguinte, a curva tende a estabilizar à medida que se "
            "prevê mais semanas adiante. Isso é esperado, não é um erro."
        ),
        "Média Móvel Ponderada": (
            "Mesma característica da média móvel simples: ao prever vários "
            "períodos adiante, a curva tende a se estabilizar. Os pesos "
            "usados (0,5 / 0,3 / 0,2) priorizam as semanas mais recentes."
        ),
        "Suavização Exponencial Simples": (
            "Este método sempre gera um único valor, repetido para todas as "
            "semanas futuras. É uma característica matemática da suavização "
            "exponencial simples, não um erro do cálculo."
        ),
        "Regressão Linear Simples": (
            "Este método assume tendência linear constante. Pode gerar "
            "previsões pouco realistas com poucos dados históricos. "
            "Previsões negativas são automaticamente ajustadas para zero."
        ),
    }

    return notas.get(metodo_nome, "")


# ============================================================
# PROCESSAMENTO E EXIBIÇÃO DE RESULTADOS
# ============================================================

if gerar:

    # Validação básica
    if not nome_produto.strip():
        st.warning("Informe o nome do produto.")
        st.stop()

    if not demanda_texto.strip():
        st.warning("Informe as demandas históricas.")
        st.stop()

    try:

        dados = [
            float(x.strip())
            for x in demanda_texto.split(",")
            if x.strip()
        ]

        if len(dados) < 3:
            st.error("Informe pelo menos 3 valores históricos.")
            st.stop()

        # ----------------------------------------------------
        # Avisos — agrupados no topo dos resultados, em ordem
        # de prioridade (mais crítico primeiro)
        # ----------------------------------------------------

        if metodo == "Método Ingênuo (Naive)":
            previsoes = metodo_ingenuo(dados, semanas_prever)
        elif metodo == "Média Móvel Simples":
            previsoes = media_movel_simples(dados, semanas_prever)
        elif metodo == "Média Móvel Ponderada":
            previsoes = media_movel_ponderada(dados, semanas_prever)
        elif metodo == "Suavização Exponencial Simples":
            previsoes = suavizacao_exponencial(dados, semanas_prever)
        else:
            previsoes = regressao_linear(dados, semanas_prever)

        previsoes, houve_correcao_negativo = aplicar_checagem_negativos(previsoes)

        st.header("2. Avisos")

        st.warning(
            "**Toda previsão é uma estimativa, não uma certeza.** "
            "Os métodos não capturam eventos externos como promoções, "
            "sazonalidade não modelada, concorrência ou crises."
        )

        if len(dados) < 8:
            st.warning(
                f"Você informou apenas {len(dados)} valores históricos. "
                "Com poucos dados, a confiabilidade da previsão e do "
                "indicador de erro (MAE) é baixa."
            )

        if houve_correcao_negativo:
            st.warning(
                "O método selecionado gerou ao menos uma previsão negativa. "
                "Esses valores foram ajustados automaticamente para zero, "
                "pois demanda negativa não é realista."
            )

        nota = nota_explicativa(metodo)
        if nota:
            st.info(nota)

        st.divider()

        # ----------------------------------------------------
        # Seção 3 — Histórico e Previsão (tabelas lado a lado)
        # ----------------------------------------------------

        st.header("3. Histórico e Previsão")

        tab_col_1, tab_col_2 = st.columns(2)

        with tab_col_1:
            st.subheader("Histórico")
            historico_df = pd.DataFrame({
                "Semana": range(1, len(dados) + 1),
                "Demanda": dados
            })
            st.dataframe(
                historico_df,
                use_container_width=True,
                hide_index=True
            )

        with tab_col_2:
            st.subheader("Previsão Futura")
            previsao_df = pd.DataFrame({
                "Semana Futura": range(
                    len(dados) + 1,
                    len(dados) + semanas_prever + 1
                ),
                "Previsão": np.round(previsoes, 2)
            })
            st.dataframe(
                previsao_df,
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        # ----------------------------------------------------
        # Seção 4 — Indicadores
        # ----------------------------------------------------

        st.header("4. Indicadores")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Média Histórica", f"{np.mean(dados):.2f}")

        with col2:
            st.metric("Maior Demanda", f"{np.max(dados):.2f}")

        with col3:
            st.metric("Menor Demanda", f"{np.min(dados):.2f}")

        with col4:
            mae = calcular_mae_backtesting(dados, metodo)
            st.metric(
                "Erro Médio (MAE)",
                f"{mae:.2f}" if mae is not None else "N/A"
            )

        if mae is not None:
            st.caption(
                f"MAE calculado por backtesting do método selecionado "
                f"('{metodo}'): simula previsões de 1 semana à frente sobre "
                "o próprio histórico e compara com os valores reais. Quanto "
                "menor o MAE, mais preciso o método foi no passado — sem "
                "garantia de repetição no futuro."
            )
        else:
            st.caption(
                "Histórico insuficiente para calcular o MAE deste método "
                "(mínimo de 4 valores)."
            )

        st.divider()

        # ----------------------------------------------------
        # Seção 5 — Gráfico
        # ----------------------------------------------------

        st.header("5. Gráfico de Histórico e Previsão")

        semanas_hist = np.arange(1, len(dados) + 1)
        semanas_fut = np.arange(
            len(dados) + 1,
            len(dados) + semanas_prever + 1
        )

        plt.rcParams.update({
            "font.size": 11,
            "axes.edgecolor": "#CCCCCC",
            "axes.labelcolor": "#333333",
            "text.color": "#333333",
        })

        fig, ax = plt.subplots(figsize=(9, 4.5))

        ax.plot(
            semanas_hist,
            dados,
            marker="o",
            color="#1F4E79",
            linewidth=2,
            markersize=6,
            label="Histórico"
        )

        ax.plot(
            semanas_fut,
            previsoes,
            marker="s",
            linestyle="--",
            color="#E07B39",
            linewidth=2,
            markersize=6,
            label="Previsão"
        )

        ax.axvline(
            x=len(dados) + 0.5,
            color="#AAAAAA",
            linestyle=":",
            linewidth=1
        )

        ax.set_title(
            f"Demanda semanal — {nome_produto} ({metodo})",
            fontsize=13,
            fontweight="bold",
            pad=12
        )
        ax.set_xlabel("Semana")
        ax.set_ylabel("Demanda")
        ax.legend(loc="upper left", frameon=False)
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        fig.tight_layout()

        st.pyplot(fig, use_container_width=True)

        st.divider()

        # ----------------------------------------------------
        # Seção 6 — Interpretação Gerencial
        # ----------------------------------------------------

        st.header("6. Interpretação Gerencial")

        st.info(interpretar(previsoes, dados))

        st.caption(
            "Interpretação baseada na comparação entre a média prevista e "
            "a média histórica (limiar fixo de 10%). Use como ponto de "
            "partida, não como conclusão final — considere também o "
            "contexto do produto e do mercado."
        )

        st.success(
            f"Previsão gerada com o método '{metodo}' "
            f"para o produto '{nome_produto}'."
        )

        st.divider()

        # ----------------------------------------------------
        # NOVO — Seção 7: Cálculo de Estoque
        # ----------------------------------------------------
        # Usa o estoque atual informado na Seção 1 e a previsão
        # já calculada acima para recomendar reposição.

        st.header("7. Cálculo de Estoque")

        resultado_estoque = calcular_estoque_recomendado(dados, previsoes)

        col_est_1, col_est_2, col_est_3 = st.columns(3)

        with col_est_1:
            st.metric(
                "Demanda Prevista (total)",
                f"{resultado_estoque['demanda_prevista_total']:.2f}"
            )

        with col_est_2:
            st.metric(
                "Estoque de Segurança",
                f"{resultado_estoque['estoque_seguranca']:.2f}"
            )

        with col_est_3:
            st.metric(
                "Estoque Recomendado",
                f"{resultado_estoque['estoque_recomendado']:.2f}"
            )

        st.caption(
            "Estoque Recomendado = Demanda Prevista (soma das semanas "
            "futuras) + Estoque de Segurança. O Estoque de Segurança é "
            "calculado como 1,0 × desvio padrão do histórico informado, "
            "cobrindo parte da variabilidade natural da demanda."
        )

        situacao, mensagem_estoque, quantidade_reposicao = avaliar_situacao_estoque(
            estoque_atual,
            resultado_estoque["estoque_recomendado"]
        )

        if situacao == "falta":
            st.error(mensagem_estoque)
        elif situacao == "excesso":
            st.warning(mensagem_estoque)
        else:
            st.success(mensagem_estoque)

        st.caption(
            "Esta comparação considera uma margem de tolerância de 10% "
            "para classificar o estoque como em equilíbrio, evitando "
            "alertas desnecessários para pequenas variações."
        )

        st.divider()

        # ----------------------------------------------------
        # NOVO — Seção 8: Análise de Sazonalidade
        # ----------------------------------------------------
        # Baseada apenas no histórico informado (não depende do
        # método de previsão escolhido nem das semanas futuras).

        st.header("8. Análise de Sazonalidade")

        analise_sazonal = analisar_sazonalidade(dados)

        col_saz_1, col_saz_2 = st.columns(2)

        with col_saz_1:
            st.metric(
                "Semana de Maior Demanda",
                f"Semana {analise_sazonal['semana_maior_demanda']}",
                f"{analise_sazonal['valor_maior_demanda']:.2f} unidades"
            )

        with col_saz_2:
            st.metric(
                "Semana de Menor Demanda",
                f"Semana {analise_sazonal['semana_menor_demanda']}",
                f"{analise_sazonal['valor_menor_demanda']:.2f} unidades"
            )

        # Gráfico específico de sazonalidade: histórico com picos e
        # vales locais destacados, para visualização rápida dos
        # períodos de maior e menor demanda.
        fig_saz, ax_saz = plt.subplots(figsize=(9, 4.5))

        ax_saz.plot(
            semanas_hist,
            dados,
            marker="o",
            color="#1F4E79",
            linewidth=2,
            markersize=6,
            label="Demanda histórica"
        )

        if analise_sazonal["picos_locais"]:
            valores_picos = [
                dados[s - 1] for s in analise_sazonal["picos_locais"]
            ]
            ax_saz.scatter(
                analise_sazonal["picos_locais"],
                valores_picos,
                color="#2E8B57",
                s=90,
                zorder=5,
                label="Pico local"
            )

        if analise_sazonal["vales_locais"]:
            valores_vales = [
                dados[s - 1] for s in analise_sazonal["vales_locais"]
            ]
            ax_saz.scatter(
                analise_sazonal["vales_locais"],
                valores_vales,
                color="#C0392B",
                s=90,
                zorder=5,
                label="Vale local"
            )

        ax_saz.set_title(
            f"Padrões de Sazonalidade — {nome_produto}",
            fontsize=13,
            fontweight="bold",
            pad=12
        )
        ax_saz.set_xlabel("Semana")
        ax_saz.set_ylabel("Demanda")
        ax_saz.legend(loc="upper left", frameon=False)
        ax_saz.grid(True, alpha=0.3)
        ax_saz.spines["top"].set_visible(False)
        ax_saz.spines["right"].set_visible(False)

        fig_saz.tight_layout()

        st.pyplot(fig_saz, use_container_width=True)

        st.info(interpretar_sazonalidade(analise_sazonal, dados))

        st.caption(
            "Esta análise identifica picos e vales dentro do próprio "
            "histórico informado, sem assumir um ciclo sazonal fixo "
            "(ex: mensal ou trimestral). Para identificar sazonalidade "
            "recorrente com confiança estatística, é recomendável um "
            "histórico mais longo, cobrindo múltiplos ciclos completos."
        )

        st.divider()

        # ----------------------------------------------------
        # NOVO — Seção 9: Comparação de Métodos
        # ----------------------------------------------------
        # Calcula a previsão e o MAE (via backtesting) dos 5 métodos
        # já existentes no app, usando o mesmo histórico informado.
        # Não repete as previsões completas de cada método — mostra
        # apenas o erro (MAE) de cada um, lado a lado, para indicar
        # qual teve melhor desempenho histórico sobre estes dados.
        # Reaproveita a função calcular_mae_backtesting já existente,
        # sem alterá-la.

        st.header("9. Comparação de Métodos")

        nomes_metodos = [
            "Método Ingênuo (Naive)",
            "Média Móvel Simples",
            "Média Móvel Ponderada",
            "Suavização Exponencial Simples",
            "Regressão Linear Simples",
        ]

        maes_comparacao = {
            nome: calcular_mae_backtesting(dados, nome)
            for nome in nomes_metodos
        }

        comparacao_df = pd.DataFrame({
            "Método": nomes_metodos,
            "MAE (backtesting)": [
                maes_comparacao[nome] if maes_comparacao[nome] is not None else "N/A"
                for nome in nomes_metodos
            ]
        })

        # Identifica o método com menor MAE entre os disponíveis
        # (ignorando os que ficaram N/A por falta de dados)
        maes_validos = {
            nome: valor for nome, valor in maes_comparacao.items()
            if valor is not None
        }

        if maes_validos:
            melhor_metodo = min(maes_validos, key=maes_validos.get)
            melhor_mae = maes_validos[melhor_metodo]
        else:
            melhor_metodo = None
            melhor_mae = None

        # Marca o método com menor MAE diretamente na coluna "Método"
        # com um ícone, em vez de usar pandas Styler (que pode ser
        # incompatível com certas versões do Streamlit ao combinar
        # com o parâmetro use_container_width).
        comparacao_df["Método"] = comparacao_df["Método"].apply(
            lambda nome: f"🏆 {nome}" if nome == melhor_metodo else nome
        )

        st.dataframe(
            comparacao_df,
            use_container_width=True,
            hide_index=True
        )

        if melhor_metodo is not None:
            st.success(
                f"🏆 Entre os métodos com MAE calculável, **{melhor_metodo}** "
                f"teve o menor erro histórico (MAE = {melhor_mae:.2f}) para "
                "os dados informados."
            )
        else:
            st.warning(
                "Não há dados históricos suficientes para calcular o MAE "
                "de nenhum dos métodos (mínimo de 4 valores históricos)."
            )

        st.warning(
            "⚠️ **O menor erro histórico não garante a melhor previsão "
            "futura.** O MAE mostrado aqui reflete apenas o desempenho de "
            "cada método sobre os dados já ocorridos. Mudanças no "
            "comportamento da demanda (sazonalidade, promoções, novos "
            "concorrentes, crises) podem fazer com que um método com erro "
            "histórico maior se saia melhor no futuro, e vice-versa."
        )

        st.divider()

        # ----------------------------------------------------
        # NOVO — Seção 10: Recomendação Gerencial
        # ----------------------------------------------------
        # Só aparece após o usuário clicar no botão abaixo. Reaproveita
        # os resultados já calculados nas Seções 6 (interpretar) e 7
        # (avaliar_situacao_estoque), sem duplicar nenhuma fórmula.
        #
        # Assim como o botão "Gerar Previsão", usa st.session_state
        # para que a Seção 10 continue visível mesmo que o usuário
        # interaja com o campo de capacidade produtiva (number_input)
        # depois de clicar — caso contrário, o rerun do Streamlit
        # causado por essa interação faria a seção desaparecer.

        recomendacao_clicada = st.button("Gerar Recomendação Gerencial")

        if recomendacao_clicada:
            st.session_state["recomendacao_gerada"] = True

        if st.session_state.get("recomendacao_gerada", False):

            st.header("10. Recomendação Gerencial")

            # Campo opcional de capacidade produtiva, exibido somente
            # aqui dentro da Seção 10 (não na Seção 1), conforme combinado.
            capacidade_produtiva = st.number_input(
                "Capacidade produtiva disponível (unidades/semana, opcional)",
                min_value=0.0,
                value=0.0,
                step=1.0,
                help="Informe quantas unidades a empresa consegue produzir "
                     "por semana para uma recomendação mais precisa sobre "
                     "necessidade de revisão de capacidade."
            )

            media_historica_rec = np.mean(dados)
            media_prevista_rec = np.mean(previsoes)
            variacao_percentual = (
                (media_prevista_rec - media_historica_rec) / media_historica_rec * 100
                if media_historica_rec != 0 else 0.0
            )

            recomendacoes = []

            # 1) Tendência da demanda — reaproveita a mesma regra da
            # função interpretar() (Seção 6), sem duplicar a fórmula:
            # só reexecuta a mesma comparação para extrair a tendência
            # como rótulo curto, usada nos itens seguintes desta lista.
            if media_prevista_rec > media_historica_rec * 1.10:
                tendencia = "crescimento"
                recomendacoes.append(
                    "📈 **Tendência da demanda:** a previsão indica "
                    "**crescimento** em relação à média histórica."
                )
            elif media_prevista_rec < media_historica_rec * 0.90:
                tendencia = "queda"
                recomendacoes.append(
                    "📉 **Tendência da demanda:** a previsão indica "
                    "**queda** em relação à média histórica."
                )
            else:
                tendencia = "estavel"
                recomendacoes.append(
                    "➡️ **Tendência da demanda:** a previsão indica "
                    "**estabilidade** em relação à média histórica."
                )

            # 2) Aumento de produção
            if tendencia == "crescimento":
                recomendacoes.append(
                    "🏭 **Produção:** como a demanda prevista está maior "
                    "que a histórica, considere **aumentar a produção** "
                    "para acompanhar esse crescimento."
                )
            elif tendencia == "queda":
                recomendacoes.append(
                    "🏭 **Produção:** como a demanda prevista está menor "
                    "que a histórica, **não há indicação de aumento de "
                    "produção** no momento."
                )
            else:
                recomendacoes.append(
                    "🏭 **Produção:** a demanda prevista está estável, "
                    "então **manter o ritmo atual de produção** parece "
                    "adequado."
                )

            # 3) e 4) Risco de excesso ou falta de estoque — reaproveita
            # diretamente o resultado já calculado na Seção 7, via
            # avaliar_situacao_estoque(), sem recalcular nada novo.
            if situacao == "falta":
                recomendacoes.append(
                    "🔴 **Risco de estoque:** há **risco de falta de "
                    f"produto** — o estoque atual está abaixo do "
                    "recomendado. Avalie repor o quanto antes."
                )
            elif situacao == "excesso":
                recomendacoes.append(
                    "🟡 **Risco de estoque:** há **risco de excesso de "
                    "estoque** — o estoque atual está acima do "
                    "recomendado. Avalie postergar novas compras."
                )
            else:
                recomendacoes.append(
                    "🟢 **Risco de estoque:** o estoque está em "
                    "equilíbrio, sem risco relevante de falta ou excesso "
                    "no momento."
                )

            # 5) Revisão de capacidade produtiva
            if capacidade_produtiva > 0:
                demanda_total_prevista = resultado_estoque["demanda_prevista_total"]

                if demanda_total_prevista > capacidade_produtiva:
                    recomendacoes.append(
                        "⚙️ **Capacidade produtiva:** a demanda prevista total "
                        f"({demanda_total_prevista:.2f}) **supera** a capacidade "
                        f"informada ({capacidade_produtiva:.2f}). Recomenda-se "
                        "**revisar a capacidade produtiva** (turnos, máquinas, "
                        "mão de obra) para evitar atrasos no atendimento."
                    )
                else:
                    recomendacoes.append(
                        "⚙️ **Capacidade produtiva:** a demanda prevista total "
                        f"({demanda_total_prevista:.2f}) está **dentro** da "
                        f"capacidade informada ({capacidade_produtiva:.2f}). "
                        "Não há indicação de necessidade de revisão de "
                        "capacidade no momento."
                    )
            else:
                limite_revisao_percentual = 10.0

                if abs(variacao_percentual) > limite_revisao_percentual:
                    recomendacoes.append(
                        "⚙️ **Capacidade produtiva:** a demanda prevista varia "
                        f"{variacao_percentual:.1f}% frente à média histórica, "
                        "uma mudança considerável. Vale **avaliar se a "
                        "capacidade produtiva atual suporta** esse novo nível "
                        "de demanda. *(Recomendação aproximada — informe a "
                        "capacidade produtiva acima para uma análise mais "
                        "precisa.)*"
                    )
                else:
                    recomendacoes.append(
                        "⚙️ **Capacidade produtiva:** a variação prevista da "
                        f"demanda é de {variacao_percentual:.1f}%, considerada "
                        "pequena. Não há indicação forte de necessidade de "
                        "revisão de capacidade. *(Recomendação aproximada — "
                        "informe a capacidade produtiva acima para uma "
                        "análise mais precisa.)*"
                    )

            for item in recomendacoes:
                st.markdown(f"- {item}")

            st.caption(
                "Esta recomendação combina resultados já calculados nas "
                "seções anteriores (Interpretação Gerencial e Estoque) com "
                "uma análise simplificada de capacidade produtiva. Use como "
                "apoio à decisão, não como substituto da análise detalhada "
                "de cada produto e do contexto real da empresa."
            )

    except ValueError:
        st.error(
            "Os valores informados devem ser números separados por vírgula."
        )

    except Exception as erro:
        st.error(f"Ocorreu um erro inesperado: {erro}")