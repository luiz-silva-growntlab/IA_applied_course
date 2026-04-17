import tf from '@tensorflow/tfjs-node'

// Exemplo de pessoas para treino (cada pessoa com idade, cor e localização)
const pessoas = [
    {nome: "Erick", idade: 30, cor: "azul", localizacao: "São Paulo"},
    {nome: "Ana", idade: 25, cor: "vermelho", localizacao: "São Paulo"},
    {nome: "Carlos", idade: 40, cor: "verde", localizacao: "São Paulo"},
]

// Vetores de entrada com valores já normalizados e one-hot encoding
// Ordem: [idade normalizada, azul, vermelho, verde, São Paulo, Rio de Janeiro]