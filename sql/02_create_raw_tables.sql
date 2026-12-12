CREATE TABLE IF NOT EXISTS raw.sales_train (
    id BIGINT PRIMARY KEY,
    date DATE NOT NULL,
    store_nbr INTEGER NOT NULL,
    family TEXT NOT NULL,
    sales DOUBLE PRECISION NOT NULL,
    onpromotion INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS raw.stores (
    store_nbr INTEGER PRIMARY KEY,
    city TEXT NOT NULL,
    state TEXT NOT NULL,
    type TEXT NOT NULL,
    cluster INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS raw.oil (
    date DATE PRIMARY KEY,
    dcoilwtico DOUBLE PRECISION NULL
);

CREATE TABLE IF NOT EXISTS raw.holidays_events (
    date DATE NOT NULL,
    type TEXT NOT NULL,
    locale TEXT NOT NULL,
    locale_name TEXT NOT NULL,
    description TEXT NOT NULL,
    transferred BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS raw.transactions (
    date DATE NOT NULL,
    store_nbr INTEGER NOT NULL,
    transactions INTEGER NOT NULL,
    PRIMARY KEY (date, store_nbr)
);