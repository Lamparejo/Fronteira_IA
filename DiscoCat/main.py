import numpy as np
from discopy.cat import Category
from discopy.tensor import Dim, Tensor
from discopy.grammar import pregroup

# ==========================================
# PASSO 1: A Categoria da Sintaxe (Pregrupos)
# ==========================================

# Definindo os tipos básicos da gramática (Objetos da categoria)
n = pregroup.Ty('n')  # Substantivo (noun)
s = pregroup.Ty('s')  # Sentença (sentence)

# Definindo as "palavras" (Morfismos/Estados) e seus tipos
# Verbos transitivos exigem um adjunto à direita (n.r) e um à esquerda (n.l)
alice = pregroup.Word("Alice", n)
bob = pregroup.Word("Bob", n)
ama = pregroup.Word("ama", n.r @ s @ n.l) # @ é o produto tensorial

# Construindo a frase via concatenação tensorial
frase = alice @ ama @ bob

# A regra de redução gramatical (os Cups fazem a aniquilação n @ n.r -> 1)
# Aqui forçamos a redução estrutural estrita
gramatica = (
    pregroup.Id(n) @ pregroup.Id(n.r) @ pregroup.Id(s) @ pregroup.Cup(n.l, n)
) >> (
    pregroup.Cup(n, n.r) @ pregroup.Id(s)
)

# O Diagrama de Cordas final da frase
diagrama_sintatico = frase >> gramatica

# ==========================================
# PASSO 2: A Categoria da Semântica (Tensores)
# ==========================================

# Mapeamento dos Objetos (Tipos gramaticais -> Dimensões do espaço vetorial)
# Vamos mapear 'n' para um R^2 e 's' para R^1 (um escalar de veracidade)
ob_map = {
    n: 2, 
    s: 1
}

# Mapeamento dos Morfismos (Palavras -> Vetores/Matrizes reais)
ar_map = {
    alice: [1, 0],
    bob: [0, 1],
    ama: [
        [[0, 1]],  # Eixo do Sujeito 0 (Alice). Ela se relaciona com o Objeto 1 (Bob).
        [[0, 0]]   # Eixo do Sujeito 1 (Bob). Zero relações aqui.
    ]
}

# ==========================================
# PASSO 3: O Funtor Fortemente Monoidal
# ==========================================

# Usamos o Functor do pregrupo e passamos a Category(Dim, Tensor) como destino.
F = pregroup.Functor(
    ob=ob_map, 
    ar=ar_map,
    cod=Category(Dim, Tensor)
)

# Avaliamos o diagrama sintático aplicando o funtor
tensor_final = F(diagrama_sintatico)

print("Diagrama Sintático colapsado.")
print(f"Significado (Tensor Semântico Final): {tensor_final.array}")