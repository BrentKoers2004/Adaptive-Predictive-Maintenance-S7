from river import dummy, forest, linear_model, optim, stats, tree
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression


def random_forest(random_state: int) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=100,
        min_samples_leaf=5,
        random_state=random_state,
        n_jobs=-1,
    )


def linear_regression(random_state: int) -> LinearRegression:
    # random_state unused, kept so all models share one signature
    return LinearRegression()


# Dashboard name -> function that builds a new, untrained model
MODELS = {
    "Random Forest": random_forest,
    "Linear Regression": linear_regression,
}


def create_model(name: str, random_state: int):
    return MODELS[name](random_state)




def online_linear(random_state: int):
    # random_state unused, kept so all models share one signature
    return linear_model.LinearRegression(optimizer=optim.SGD(0.001))


def online_tree(random_state: int):
    # random_state unused, the tree has no randomness
    return tree.HoeffdingTreeRegressor()


def online_forest(random_state: int):
    return forest.AMFRegressor(seed=random_state)


def online_mean(random_state: int):
    # Baseline: ignores the sensors and predicts the mean RUL seen so far
    return dummy.StatisticRegressor(stats.Mean())


# Dashboard name -> function that builds a new, untrained online model
ONLINE_MODELS = {
    "Linear": online_linear,
    "Tree": online_tree,
    "Forest": online_forest,
    "Gemiddelde (baseline)": online_mean,
}

