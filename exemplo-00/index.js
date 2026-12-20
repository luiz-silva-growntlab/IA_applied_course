import tf from '@tensorflow/tfjs-node';

async function trainModel(inputXs, outputYs) {
    // Criamos o modelo sequencial
    const model = tf.sequential();

    // Primeira camada da rede:
    // entrada de 7 posições (idade normalizada, azul, vermelho, verde, São Paulo, Rio, Curitiba)
    // 80 neurônios na camada oculta -> +neuronios +complexidade + processamento
    // função de ativação ReLU:
    // age como um filtro, deixando somente os dados interessantes seguirem viagem na rede
    // se a info q chegou nesse neuronio é positiva, passa para frente, se não, é descartada.
    model.add(tf.layers.dense({ units: 80, activation: 'relu', inputShape: [7] }));

    // Saída da rede: 3 neurônios, um para cada categoria (premium, medium, basic)
    // função de ativação softmax: transforma os valores de saída em probabilidades
    model.add(tf.layers.dense({ units: 3, activation: 'softmax' }));

    // compilamos o modelo
    // optimizer Adam (Adaptive Moment Destination): algoritmo de otimização que ajusta os pesos da rede para minimizar o erro comparando com o histórico de erros anteriores
    // loss categoricalCrossentropy: função de perda usada para problemas de classificação multiclasse -> compara scores de cada categoria com a resposta certa
    // metrics accuracy: métrica de acurácia, que mede a proporção de previsões corretas em relação ao total de previsões feitas
    model.compile({optimizer: 'adam', loss: 'categoricalCrossentropy', metrics: ['accuracy']});


    // Treinamento do modelo
    // verbose: 0: sem logs
    // epochs: número de vezes que o modelo vai passar por todo o dataset de treino
    // shuffle: embaralha os dados a cada época, para evitar que a rede aprenda padrões específicos da ordem dos dados e evitar viés
    await model.fit(
        inputXs, 
        outputYs, {
        verbose: 0,
        epochs: 100,
        shuffle: true,
        callbacks: {
            onEpochEnd: (epoch, logs) => {
                console.log(`Epoch ${epoch + 1}: loss = ${logs.loss.toFixed(4)}, accuracy = ${logs.acc.toFixed(4)}`);
            }
        }
    });

    return model;
}

async function predict(model, pessoaTensorNormalizada) {
    // transformar o array de entrada em um tensor 2D
    const pessoaTensor = tf.tensor2d(pessoaTensorNormalizada);

    // Fazemos a previsão com o modelo treinado (output: tensor de 3 probabilidades)
    const prediction = model.predict(pessoaTensor);

    // Obtemos o índice da categoria com maior probabilidade
    const predArray = await prediction.array();

    return predArray[0].map((prob, index) => ({
        prob,
        index
        })
    );
}
// Exemplo de pessoas para treino (cada pessoa com idade, cor e localização)
// const pessoas = [
//     { nome: "Erick", idade: 30, cor: "azul", localizacao: "São Paulo" },
//     { nome: "Ana", idade: 25, cor: "vermelho", localizacao: "Rio" },
//     { nome: "Carlos", idade: 40, cor: "verde", localizacao: "Curitiba" }
// ];

// Vetores de entrada com valores já normalizados e one-hot encoded
// Ordem: [idade_normalizada, azul, vermelho, verde, São Paulo, Rio, Curitiba]
// const tensorPessoas = [
//     [0.33, 1, 0, 0, 1, 0, 0], // Erick
//     [0, 0, 1, 0, 0, 1, 0],    // Ana
//     [1, 0, 0, 1, 0, 0, 1]     // Carlos
// ]

// Usamos apenas os dados numéricos, como a rede neural só entende números.
// tensorPessoasNormalizado corresponde ao dataset de entrada do modelo.
const tensorPessoasNormalizado = [
    [0.33, 1, 0, 0, 1, 0, 0], // Erick
    [0, 0, 1, 0, 0, 1, 0],    // Ana
    [1, 0, 0, 1, 0, 0, 1]     // Carlos
]

// Labels das categorias a serem previstas (one-hot encoded)
// [premium, medium, basic]
const labelsNomes = ["premium", "medium", "basic"]; // Ordem dos labels
const tensorLabels = [
    [1, 0, 0], // premium - Erick
    [0, 1, 0], // medium - Ana
    [0, 0, 1]  // basic - Carlos
];

// Criamos tensores de entrada (xs) e saída (ys) para treinar o modelo
const inputXs = tf.tensor2d(tensorPessoasNormalizado)
const outputYs = tf.tensor2d(tensorLabels)

// quanto mais dados melhor, mais preciso será o modelo. A rede neural aprende a partir de exemplos, então quanto mais exemplos ela tiver, melhor ela conseguirá generalizar e fazer previsões precisas para novos dados.
const model = await trainModel(inputXs, outputYs);

const pessoa = {
    nome: "zé",
    idade: 28,
    cor: "verde",
    localizacao: "Curitiba"
}

// Normalizamos os dados da pessoa para fazer a previsão
// Exemplo: idade normalizada = (idade - idade_min) / (idade_max - idade_min)
const pessoaTensorNormalizada = [
    [
        0.2, // idade normalizada
        0,   // azul
        0,   // vermelho
        1,   // verde
        0,   // São Paulo
        0,   // Rio
        1    // Curitiba
    ]
]

const prediction = await predict(model, pessoaTensorNormalizada);
const results = prediction.sort((a, b) => b.prob - a.prob)
    .map(p => `${labelsNomes[p.index]}: ${(p.prob * 100).toFixed(2)}%`);

console.log(`Previsão para ${pessoa.nome}:`);
results.forEach(result => console.log(result));