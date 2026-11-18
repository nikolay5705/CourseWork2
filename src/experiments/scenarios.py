import config


def scenario_params(scenario, level):
    key, values = config.SWEEPS[scenario]
    params = dict(config.BASE)
    value = values[level]
    params[key] = value

    if scenario == "init":
        params["tau"] = config.TAU_BY_THETA[value]

    return params, value


def scenario_names():
    return list(config.SWEEPS.keys())


def n_levels(scenario):
    return len(config.SWEEPS[scenario][1])
