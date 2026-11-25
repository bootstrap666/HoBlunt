import numpy as np
import pywt
from Haar.Haar_matrix import Haar_matrix

class Haar_WP_matrix(Haar_matrix):

    def __init__(self, max_level, x):
        self.max_level = self._validate_max_level(max_level)
        self.transform_matrix = self._build_matrix(x)

    def _build_matrix(self, x):

        wp = pywt.WaveletPacket(
            data=x,
            wavelet="haar",
            mode="symmetric",
            maxlevel=self.max_level,
        )

        current = wp
        leaves = []

        # Busca gulosa
        for _ in range(self.max_level):
        
            a = current.get_subnode("a")
            d = current.get_subnode("d", decompose=False)
        
            power_a = np.mean(a.data**2)
            power_d = np.mean(d.data**2)
        
            if power_a >= power_d:
                leaves.append(d)
                current = a
            else:
                leaves.append(a)
                current = d
        
        leaves.append(current)
        
        # Ordenação: nós mais profundos primeiro.
        # Empates: ordem natural dos caminhos.
        leaves.sort(key=lambda node: (-node.level, node.path))

        self.leaf_paths = tuple(node.path for node in leaves)

        print("Partição selecionada:", self.leaf_paths)
        
        N = 2**self.max_level
        matrix = np.zeros((N, N), dtype=float)
        
        # Nova árvore, independente daquela usada na seleção gulosa.
        synthesis_wp = pywt.WaveletPacket(
            data=None,
            wavelet="haar",
            mode="symmetric",
            maxlevel=self.max_level,
        )
        
        # Cria os vetores de coeficientes de cada folha.
        leaf_nodes = {}
        
        for leaf in leaves:
            coeff_length = N // (2**leaf.level)
        
            synthesis_wp[leaf.path] = np.zeros(coeff_length)
            leaf_nodes[leaf.path] = synthesis_wp[leaf.path]
        
        # Cada coeficiente unitário gera uma coluna da matriz.
        column = 0
        
        for leaf in leaves:
            node = leaf_nodes[leaf.path]
        
            for k in range(node.data.size):
        
                node.data[k] = 1.0
        
                vector = synthesis_wp.reconstruct(update=False)
        
                if vector.size != N:
                    raise RuntimeError(
                        f"Unexpected reconstruction length: {vector.size}"
                    )
        
                matrix[:, column] = vector
        
                node.data[k] = 0.0
                column += 1
        
        if column != N:
            raise RuntimeError(
                f"Expected {N} basis vectors, generated {column}"
            )
        return matrix