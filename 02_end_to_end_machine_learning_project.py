import marimo

__generated_with = "0.23.10"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Get the data

    The task is to predict median house values in Californian districts, given a number of features from these districts.
    """)
    return


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl
    import polars.selectors as cs
    import sklearn
    import tarfile
    import urllib.request

    from pathlib import Path

    alt.data_transformers.enable("vegafusion")
    return Path, alt, cs, mo, np, pl, tarfile, urllib


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Download the data
    """)
    return


@app.cell
def _(Path, pl, tarfile, urllib):
    def load_house_data() -> pl.DataFrame:
        tarball_path = Path("datasets/housing.tgz")
        if not tarball_path.is_file():
            Path("datasets").mkdir(parents=True, exist_ok=True)
            url = "https://github.com/ageron/data/raw/main/housing.tgz"
            urllib.request.urlretrieve(url, tarball_path)
            with tarfile.open(tarball_path) as housing_tarball:
                housing_tarball.extractall(path="datasets", filter="data")
        return pl.read_csv(Path("datasets/housing/housing.csv"))

    return (load_house_data,)


@app.cell
def _(load_house_data):
    housing_full = load_house_data()
    return (housing_full,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Take a quick look at the data structure
    """)
    return


@app.cell
def _(housing_full):
    housing_full.head()
    return


@app.cell
def _(housing_full):
    housing_full.glimpse()
    return


@app.cell
def _(housing_full):
    housing_full["ocean_proximity"].value_counts(sort=True)
    return


@app.cell
def _(housing_full):
    housing_full.describe()
    return


@app.cell
def _(alt, cs, housing_full, pl):
    def chart_histogram(
        df: pl.DataFrame,
        variable: str,
        maxbins: int = 50,
        height: int = 125,
        width: int = 250,
    ) -> alt.Chart:
        return (
            alt.Chart(housing_full)
            .mark_bar()
            .encode(
                x=alt.X(variable + ":Q").bin(maxbins=maxbins).title(None),
                y=alt.Y("count()").title(None),
            )
            .properties(title=variable.capitalize(), height=height, width=width)
        )


    def chart_histogram_grid(df: pl.DataFrame, columns: int = 3) -> alt.ConcatChart:
        return alt.ConcatChart(
            concat=[
                chart_histogram(df, col) for col in df.select(cs.numeric()).columns
            ],
            columns=columns,
        )


    chart_histogram_grid(housing_full, 3)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Create a test set
    """)
    return


@app.cell
def _(housing_full, np, pl):
    def shuffle_and_split_data(
        df: pl.DataFrame, test_ratio: float, rng: np.random.Generator
    ) -> (pl.DataFrame, pl.DataFrame):
        shuffled_indices = rng.permutation(len(df))
        test_set_size = int(len(df) * test_ratio)
        test_indices, train_indices = (
            shuffled_indices[:test_set_size],
            shuffled_indices[test_set_size:],
        )
        return df[train_indices], df[test_indices]


    rng = np.random.default_rng(seed=42)

    train_set, test_set = shuffle_and_split_data(housing_full, 0.2, rng)

    print(
        f"Records in training set: {len(train_set)}\nRecords in testing set: {len(test_set)}"
    )
    return


if __name__ == "__main__":
    app.run()
