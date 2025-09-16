import debugFactory from "debug";

type Neuron = {
  weights: number[];
  bias: number;
  activationFnIdx: number;
};

type Position = { x: number; y: number };

type ActorState = {
  action: Action;
  energy: number;
  grumpy: number;
  neuralNetwork: Array<Array<Neuron>>;
  position: Position;
  timeAlive: number;
};

type GameStats = {
  deadActors: ActorState[];
};

type FieldState = {
  actors: ActorState[];
  apples: Position[];
  gravesites: Position[];
};

const ACTOR_AMOUNT = 50;
const APPLE_AMOUNT = 100;
const GENERATION_AMOUNT = 100000;
const INPUT_SIGNALS = 15; // Nearest apple x, nearest apple y, number of nearby actors, current energy level
const HIDDEN_NEURONS = 15;
const OUTPUT_SIGNALS = 8; // move-up, move-down, move-left, move-right, eat, wait, attack, defend

const FIELD_WIDTH = 30;
const FIELD_HEIGHT = 30;

const SHORT_SIGHT_RANGE = 10;

const DELAY_MS = 50;

const DETERMINISTIC = false; // If true, actors use simple hardcoded logic. If false, they use their neural networks.

const STARTING_ENERGY = 10;

const debugMove = debugFactory("move");
const debugAction = debugFactory("action");
const debugEnergy = debugFactory("energy");
const debugTimeAlive = debugFactory("timeAlive");

debugMove.enabled = false;
debugAction.enabled = false;
debugEnergy.enabled = false;
debugTimeAlive.enabled = false;

const activationFunctions = [
  (x: number) => Math.max(0, x), // ReLU
  (x: number) => 1 / (1 + Math.exp(-x)), // Sigmoid
  (x: number) => Math.tanh(x), // Tanh
];

const actions = [
  "move-up",
  "move-down",
  "move-left",
  "move-right",
  "eat",
  "wait",
  "attack",
  "defend",
] as const;
type Action = (typeof actions)[number];

const getActorInputs = (field: FieldState, actor: ActorState) => {
  // Inputs for the actor's "neural network"

  // 1. Distance to nearest apple (x and y) with distance SHORT_SIGHT_RANGE
  const nearestApple = field.apples.reduce(
    (nearest, apple) => {
      const dist =
        Math.abs(apple.x - actor.position.x) +
        Math.abs(apple.y - actor.position.y);
      const nearestDist = nearest
        ? Math.abs(nearest.x - actor.position.x) +
          Math.abs(nearest.y - actor.position.y)
        : Infinity;
      return dist < nearestDist && dist <= SHORT_SIGHT_RANGE ? apple : nearest;
    },
    null as Position | null,
  );
  const appleDx = nearestApple
    ? (nearestApple.x - actor.position.x) / SHORT_SIGHT_RANGE
    : 0;
  const appleDy = nearestApple
    ? (nearestApple.y - actor.position.y) / SHORT_SIGHT_RANGE
    : 0;

  // 2. Number of other actors with distance SHORT_SIGHT_RANGE (normalized to 0-1)
  const nearbyActors = field.actors.filter((other) => {
    if (other === actor) return false;
    const dist =
      Math.abs(other.position.x - actor.position.x) +
      Math.abs(other.position.y - actor.position.y);
    return dist <= SHORT_SIGHT_RANGE;
  }).length;
  const maxNearbyActors = 10; // Arbitrary cap for normalization
  const nearbyActorsNormalized =
    nearbyActors > maxNearbyActors ? 1 : nearbyActors / maxNearbyActors;

  // 3. Current energy level (normalized to 0-1)
  const energyLevel = actor.energy / 100;

  // 4. Grumpiness level (0-1)
  const grumpinessLevel = actor.grumpy;

  // 5-8. If there is an apple directly above, below, left, or right (4 binary inputs)
  const appleAbove = field.apples.some(
    (apple) => apple.x === actor.position.x && apple.y === actor.position.y - 1,
  )
    ? 1
    : 0;
  const appleBelow = field.apples.some(
    (apple) => apple.x === actor.position.x && apple.y === actor.position.y + 1,
  )
    ? 1
    : 0;
  const appleLeft = field.apples.some(
    (apple) => apple.x === actor.position.x - 1 && apple.y === actor.position.y,
  )
    ? 1
    : 0;
  const appleRight = field.apples.some(
    (apple) => apple.x === actor.position.x + 1 && apple.y === actor.position.y,
  )
    ? 1
    : 0;

  // 9-12. If there is another actor directly above, below, left or right (4 binary inputs)
  const actorAbove = field.actors.some(
    (other) =>
      other !== actor &&
      other.position.x === actor.position.x &&
      other.position.y === actor.position.y - 1,
  )
    ? 1
    : 0;
  const actorBelow = field.actors.some(
    (other) =>
      other !== actor &&
      other.position.x === actor.position.x &&
      other.position.y === actor.position.y + 1,
  )
    ? 1
    : 0;
  const actorLeft = field.actors.some(
    (other) =>
      other !== actor &&
      other.position.x === actor.position.x - 1 &&
      other.position.y === actor.position.y,
  )
    ? 1
    : 0;
  const actorRight = field.actors.some(
    (other) =>
      other !== actor &&
      other.position.x === actor.position.x + 1 &&
      other.position.y === actor.position.y,
  )
    ? 1
    : 0;

  // 13. If there is another apple exactly here (1 binary input)
  const appleHere = field.apples.some(
    (apple) =>
      apple.x === actor.position.x && apple.y === actor.position.y,
  )
    ? 1
    : 0;

  // 14. If there is another actor exactly here (1 binary input)
  const actorHere = field.actors.some(
    (other) =>
      other !== actor &&
      other.position.x === actor.position.x &&
      other.position.y === actor.position.y,
  )
    ? 1
    : 0;

  // Return all inputs as an array
  return [
    appleDx,
    appleDy,
    nearbyActorsNormalized,
    energyLevel,
    grumpinessLevel,
    appleAbove,
    appleBelow,
    appleLeft,
    appleRight,
    actorAbove,
    actorBelow,
    actorLeft,
    actorRight,
    appleHere,
    actorHere,
  ];
};

const makeNeuronLayer = (
  inputCount: number,
  neuronCount: number,
): Array<Neuron> => {
  return Array.from({ length: neuronCount }, () => ({
    weights: Array.from({ length: inputCount }, () => Math.random() * 2 - 1), // Weights between -1 and 1
    bias: Math.random() * 2 - 1, // Bias between -1 and 1
    activationFnIdx: Math.floor(Math.random() * activationFunctions.length),
  }));
};

const makeInitalNeuralNetwork = (): Array<Array<Neuron>> => {
  return [
    makeNeuronLayer(INPUT_SIGNALS, HIDDEN_NEURONS),
    makeNeuronLayer(HIDDEN_NEURONS, HIDDEN_NEURONS),
    makeNeuronLayer(HIDDEN_NEURONS, HIDDEN_NEURONS),
    makeNeuronLayer(HIDDEN_NEURONS, HIDDEN_NEURONS),
    makeNeuronLayer(HIDDEN_NEURONS, OUTPUT_SIGNALS),
  ];
};

const mutateNeuralNetwork = (
  neuronLayers: Array<Array<Neuron>>,
): Array<Array<Neuron>> => {
  return neuronLayers.map((layer) =>
    layer.map((neuron) => ({
      weights: neuron.weights.map((weight) =>
        Math.random() < 0.1 ? weight + (Math.random() * 0.2 - 0.1) : weight,
      ), // 10% chance to mutate each weight
      bias:
        Math.random() < 0.1
          ? neuron.bias + (Math.random() * 0.2 - 0.1)
          : neuron.bias, // 10% chance to mutate bias
      activationFnIdx: neuron.activationFnIdx, // Keep the same activation function
    })),
  );
};

const getActorOutputs = (
  neuronLayers: Array<Array<Neuron>>,
  inputs: number[],
): Action => {
  let layerInputs = inputs;
  neuronLayers.forEach((layer) => {
    const layerOutputs = layer.map((neuron) => {
      const weightedSum = neuron.weights.reduce(
        (sum, weight, index) => sum + weight * layerInputs[index],
        neuron.bias,
      );
      return activationFunctions[neuron.activationFnIdx](weightedSum);
    });
    layerInputs = layerOutputs;
  });
  const maxOutputIndex = layerInputs.reduce(
    (maxIndex, value, index, arr) => (value > arr[maxIndex] ? index : maxIndex),
    0,
  );
  return actions[maxOutputIndex];
};

const random = (max: number) => Math.floor(Math.random() * max);
const randomX = () => random(FIELD_WIDTH);
const randomY = () => random(FIELD_HEIGHT);
const randomPosition = (): Position => ({ x: randomX(), y: randomY() });

const makeField = (actors: ActorState[], numApples: number): FieldState => ({
  actors: structuredClone(actors),
  apples: Array.from({ length: numApples }, randomPosition),
  gravesites: [],
});

const displayField = (field: FieldState) => {
  console.clear();
  const grid = Array.from({ length: FIELD_HEIGHT }, () =>
    Array.from({ length: FIELD_WIDTH }, () => "."),
  );
  field.apples.forEach((apple) => {
    grid[apple.y][apple.x] = "O";
  });
  field.gravesites.forEach((grave) => {
    grid[grave.y][grave.x] = "#";
  });
  field.actors.forEach((actor, index) => {
    grid[actor.position.y][actor.position.x] = "X";
  });

  const gridString = grid.map((row) => row.join(" ")).join("\n");
  const statsString = `Actors: ${field.actors.length} | Apples: ${field.apples.length} | Gravesites: ${field.gravesites.length}`;
  const decisions = field.actors.reduce(
    (acc, actor) => {
      acc[actor.action] = (acc[actor.action] || 0) + 1;
      return acc;
    },
    {} as Record<Action, number>,
  );
  const decisionsString = `Decisions: ${actions
    .map((action) => `${action}=${decisions[action] || 0}`)
    .join(", ")}`;

  console.log([gridString, statsString, decisionsString].join("\n"));
};

const tickMove = (field: FieldState) => {
  field.actors.forEach((actor) => {
    // Simple logic: move towards the nearest apple
    const nearestApple = field.apples.reduce(
      (nearest, apple) => {
        const dist =
          Math.abs(apple.x - actor.position.x) +
          Math.abs(apple.y - actor.position.y);
        const nearestDist = nearest
          ? Math.abs(nearest.x - actor.position.x) +
            Math.abs(nearest.y - actor.position.y)
          : Infinity;
        return dist < nearestDist ? apple : nearest;
      },
      null as Position | null,
    );
    if (!nearestApple) return;
    const dx = Math.sign(nearestApple.x - actor.position.x);
    const dy = Math.sign(nearestApple.y - actor.position.y);
    debugMove(
      `Actor at (${actor.position.x},${actor.position.y}) moves (${dx},${dy}) towards apple at (${nearestApple.x},${nearestApple.y})`,
    );
    actor.position.x += dx;
    actor.position.y += dy;
  });
};

const tickAction = (field: FieldState) => {
  field.actors.forEach((actor) => {
    // If standing on apple, wait for another actor to join
    // If there is another actor, then either eat together or alone based on grumpiness
    const appleHere = field.apples.find(
      (apple) => apple.x === actor.position.x && apple.y === actor.position.y,
    );
    if (!appleHere) {
      debugAction(
        `Actor at (${actor.position.x},${actor.position.y}) finds no apple to eat`,
      );
      return;
    }
    const othersHere = field.actors.filter(
      (other) =>
        other !== actor &&
        other.position.x === actor.position.x &&
        other.position.y === actor.position.y &&
        other.energy > 0,
    );
    if (othersHere.length === 0) {
      debugAction(
        `Actor at (${actor.position.x},${actor.position.y}) is alone on apple and waits`,
      );
      return; // No one to eat with
    }

    // If both are grumpy and wait to eat alone, then apple is wasted
    if (actor.grumpy > 0.5 && othersHere.every((other) => other.grumpy > 0.5)) {
      field.apples = field.apples.filter((apple) => apple !== appleHere); // Remove wasted apple
      debugAction(
        `Actors at (${actor.position.x},${actor.position.y}) are all grumpy and waste the apple`,
      );
      return;
    }

    // If one is grumpy and the other is not, grumpy actor eats alone
    if (actor.grumpy > 0.5 && othersHere.some((other) => other.grumpy <= 0.5)) {
      actor.energy += 2;
      field.apples = field.apples.filter((apple) => apple !== appleHere);
      debugAction(
        `Grumpy actor at (${actor.position.x},${actor.position.y}) eats alone`,
      );
      return;
    }

    // If neither are grumpy, eat together
    if (
      actor.grumpy <= 0.5 &&
      othersHere.every((other) => other.grumpy <= 0.5)
    ) {
      actor.energy += 1;
      othersHere.forEach((other) => {
        other.energy += 1;
      });
      field.apples = field.apples.filter((apple) => apple !== appleHere);
      debugAction(
        `Actors at (${actor.position.x},${actor.position.y}) eat together`,
      );
      return;
    }
  });
};

const tickLosingEnergyAndDying = (field: FieldState, stats: GameStats) => {
  field.actors.forEach((actor) => {
    actor.energy -= 1;
    if (actor.energy <= 0) {
      actor.energy = 0; // Dead
      debugEnergy(
        `Actor at (${actor.position.x},${actor.position.y}) has died of energy depletion after ${actor.timeAlive} ticks.`,
      );
      field.gravesites.push({ x: actor.position.x, y: actor.position.y });
      stats.deadActors.push(actor);
    }
  });
  field.actors = field.actors.filter((actor) => actor.energy > 0); // Remove dead actors
};

const tickIncreaseTimeAlive = (field: FieldState) => {
  field.actors.forEach((actor) => {
    actor.timeAlive += 1;
  });
};

const tickNeuralNetworkMakeDecision = (field: FieldState) => {
  field.actors.forEach((actor) => {
    const inputs = getActorInputs(field, actor);
    actor.action = getActorOutputs(actor.neuralNetwork, inputs);
    debugAction(
      `Actor at (${actor.position.x},${actor.position.y}) decides to ${actor.action}`,
    );
  });
};

const tickNeuralNetworkPerformAction = (field: FieldState) => {
  field.actors.forEach((actor) => {
    switch (actor.action) {
      case "move-up":
        if (actor.position.y > 0) actor.position.y -= 1;
        break;
      case "move-down":
        if (actor.position.y < FIELD_HEIGHT - 1) actor.position.y += 1;
        break;
      case "move-left":
        if (actor.position.x > 0) actor.position.x -= 1;
        break;
      case "move-right":
        if (actor.position.x < FIELD_WIDTH - 1) actor.position.x += 1;
        break;
      case "eat":
        // Try to eat if on an apple
        const appleHere = field.apples.find(
          (apple) =>
            apple.x === actor.position.x && apple.y === actor.position.y,
        );
        if (appleHere) {
          actor.energy += 10; // Eating restores 2 energy
          field.apples = field.apples.filter((apple) => apple !== appleHere);
          debugAction(
            `Actor at (${actor.position.x},${actor.position.y}) eats an apple`,
          );
        } else {
          debugAction(
            `Actor at (${actor.position.x},${actor.position.y}) tries to eat but finds no apple`,
          );
        }
        break;
      case "wait":
        // Do nothing
        debugAction(`Actor at (${actor.position.x},${actor.position.y}) waits`);
        break;
      case "attack":
        // Try to attack another actor in the same position
        const otherHere = field.actors.find(
          (other) =>
            other !== actor &&
            other.position.x === actor.position.x &&
            other.position.y === actor.position.y,
        );
        if (otherHere) {
          if (otherHere.action !== "defend") {
            debugAction(
              `Actor at (${actor.position.x},${actor.position.y}) attacks another actor`,
            );
            actor.energy += 5; // Successful attack loses 5 energy
            otherHere.energy -= 10; // Attacked actor loses 10 energy
          } else {
            debugAction(
              `Actor at (${actor.position.x},${actor.position.y}) attacks but the other actor defends`,
            );
            actor.energy -= 5; // Successful attack loses 5 energy
            otherHere.energy -= 0; // Defending actor loses only 0 energy
          }
        }
        break;
      case "defend":
        // Do nothing special, just a placeholder for defending
        debugAction(
          `Actor at (${actor.position.x},${actor.position.y}) defends`,
        );
        break;
    }
  });
};

const tickNeuralNetwork = (field: FieldState) => {
  tickNeuralNetworkMakeDecision(field);
  tickNeuralNetworkPerformAction(field);
};

const tick = (field: FieldState, stats: GameStats) => {
  // @ts-expect-error I KNOW BRO
  if (DETERMINISTIC === true) {
    tickMove(field);
    tickAction(field);
    tickLosingEnergyAndDying(field, stats);
    tickIncreaseTimeAlive(field);
    return;
  }

  tickNeuralNetwork(field);
  tickLosingEnergyAndDying(field, stats);
  tickIncreaseTimeAlive(field);
};

const checkIfApplesLeft = (field: FieldState) => field.apples.length > 0;

const stopSimulation = (field: FieldState) => {
  if (field.actors.length === 0) return true;
  if (!checkIfApplesLeft(field)) return true;
  return false;
};

const displayStats = (stats: GameStats) => {
  // Display amount of dead grumpy vs non-grumpy actors
  const grumpyDead = stats.deadActors.filter(
    (actor) => actor.grumpy > 0.5,
  ).length;
  const nonGrumpyDead = stats.deadActors.filter(
    (actor) => actor.grumpy <= 0.5,
  ).length;
  console.log(`Total grumpy dead actors: ${grumpyDead}`);
  console.log(`Total non-grumpy dead actors: ${nonGrumpyDead}`);

  // Average time alive of dead grumpy vs non-grumpy actors
  const avgTimeAlive = (actors: ActorState[]) =>
    actors.reduce((sum, actor) => sum + actor.timeAlive, 0) / actors.length ||
    0;
  console.log(
    `Average time alive of grumpy dead actors: ${avgTimeAlive(stats.deadActors.filter((actor) => actor.grumpy > 0.5)).toFixed(2)}`,
  );
  console.log(
    `Average time alive of non-grumpy dead actors: ${avgTimeAlive(stats.deadActors.filter((actor) => actor.grumpy <= 0.5)).toFixed(2)}`,
  );

  // Display timeAlive of longest living grumpy vs non-grumpy actor
  const maxTimeAlive = (actors: ActorState[]) =>
    actors.reduce((max, actor) => Math.max(max, actor.timeAlive), 0);
  console.log(
    `Longest living grumpy actor lived: ${maxTimeAlive(stats.deadActors.filter((actor) => actor.grumpy > 0.5))} ticks`,
  );
  console.log(
    `Longest living non-grumpy actor lived: ${maxTimeAlive(stats.deadActors.filter((actor) => actor.grumpy <= 0.5))} ticks`,
  );
};

const makeActor = () => ({
  action: "wait" as const,
  energy: STARTING_ENERGY,
  grumpy: Math.random(),
  neuralNetwork: makeInitalNeuralNetwork(),
  position: randomPosition(),
  timeAlive: 0,
});

const waitFor = (ms: number) =>
  new Promise((resolve) => setTimeout(resolve, ms));

let generationCounter = 0;
const runGeneration = async (actors: ActorState[]) => {
  const stats: GameStats = {
    deadActors: [],
  };
  const field = makeField(actors, APPLE_AMOUNT);
  while (!stopSimulation(field)) {
    if (generationCounter % 1000 === 0) {
      displayField(field);
      await waitFor(DELAY_MS); // Slow down for visibility
    }
    tick(field, stats);
  }
  // displayStats(stats);
  generationCounter += 1;
  return stats;
};

// Pick 20% best performers and use them as is.
// 60% are mutated versions of the best 20%.
// Last 20% are new random actors.
const mutateNewGeneration = (stats: GameStats): Array<ActorState> => {
  const sortedByTimeAlive = [...stats.deadActors].sort(
    (a, b) => b.timeAlive - a.timeAlive,
  );
  const top20PercentCount = Math.ceil(sortedByTimeAlive.length * 0.2);
  const top20Percent = sortedByTimeAlive.slice(0, top20PercentCount);
  const newGeneration: Array<ActorState> = [];
  // Add top 20% as is
  top20Percent.forEach((actor) => {
    newGeneration.push({
      action: "wait" as const,
      energy: STARTING_ENERGY,
      grumpy: actor.grumpy,
      neuralNetwork: actor.neuralNetwork,
      position: randomPosition(),
      timeAlive: 0,
    });
  });
  // Add 60% mutated versions of top 20%
  const mutateCount = Math.ceil(sortedByTimeAlive.length * 0.6);
  for (let i = 0; i < mutateCount; i++) {
    const actorToMutate =
      top20Percent[Math.floor(Math.random() * top20Percent.length)];
    newGeneration.push({
      action: "wait" as const,
      energy: STARTING_ENERGY,
      grumpy: actorToMutate.grumpy,
      neuralNetwork: mutateNeuralNetwork(actorToMutate.neuralNetwork),
      position: randomPosition(),
      timeAlive: 0,
    });
  }
  // Add 20% new random actors
  const newRandomCount =
    ACTOR_AMOUNT - top20PercentCount - mutateCount > 0
      ? ACTOR_AMOUNT - top20PercentCount - mutateCount
      : 0;
  for (let i = 0; i < newRandomCount; i++) {
    newGeneration.push(makeActor());
  }
  return newGeneration;
};

const checkEndOfSimulation = (generation: Array<ActorState>) => {
  const grumpyCount = generation.filter((actor) => actor.grumpy > 0.5).length;
  const nonGrumpyCount = generation.filter(
    (actor) => actor.grumpy <= 0.5,
  ).length;
  if (grumpyCount === 0 || nonGrumpyCount === 0) {
    console.warn(
      "Warning: Generation has become non-viable (all grumpy or all non-grumpy). We are done here.",
    );
    return true;
  }
  return false;
};

const run = async () => {
  const generations: Array<Array<ActorState>> = [];
  generations.push(Array.from({ length: ACTOR_AMOUNT }, makeActor));

  let currentGeneration = generations[0];
  for (let i = 0; i < GENERATION_AMOUNT; i++) {
    // console.log(`\n--- Generation ${i + 1} ---`);
    const stats = await runGeneration(currentGeneration);
    // if (checkEndOfSimulation(currentGeneration)) break;
    const newGeneration = mutateNewGeneration(stats);
    generations.push(newGeneration);
    currentGeneration = newGeneration;
  }
};

run();
