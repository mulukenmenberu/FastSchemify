<div align="center">
  <img src="logo.png" alt="FastSchemify logo" width="200"/>

  # FastSchemify

  Connect to an existing SQL database and generate a FastAPI project with CRUD endpoints for every table.
</div>

[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-009688.svg)](https://fastapi.tiangolo.com/)

FastSchemify reads the live schema of a relational database and writes a runnable FastAPI application. Each table becomes a router with list, read, create, update, and delete endpoints, plus Pydantic request models and OpenAPI docs.

It does not create or migrate the database. Point it at a database you already have.
<img width="1920" height="1080" alt="fastapi-schema-generator-architecture" src="https://github.com/user-attachments/assets/918f92dd-381d-4935-80de-2de3ab9458bd" />



## What you get

- Schema discovery for tables, columns, types, nullability, defaults, primary keys, and foreign keys
- A generated FastAPI app with a service layer, SQLAlchemy models, and Pydantic schemas
- CRUD routes for every table
- Pagination, sorting, and equality filters on list endpoints
- Swagger UI and ReDoc from the generated OpenAPI schema
- MySQL, PostgreSQL, and SQLite

The default generator uses SQLAlchemy ORM. A raw SQL mode is also available.

## Supported databases

| Database | `DB_TYPE` | Driver used by the generator |
| --- | --- | --- |
| MySQL | `mysql` | PyMySQL |
| PostgreSQL | `postgresql` | psycopg2 |
| SQLite | `sqlite` | the Python `sqlite3` module, or SQLAlchemy for ORM mode |

## Requirements

- Python 3.8 or newer
- A reachable MySQL, PostgreSQL, or SQLite database

## Install

```bash
git clone https://github.com/mulukenmenberu/FastSchemify.git
cd FastSchemify
pip install -r requirements.txt
```

## Configure

Create a `.env` file in the project root. FastSchemify reads it before generating.

### MySQL

```env
DB_TYPE=mysql
DB_HOST=localhost
DB_PORT=3306
DB_NAME=your_database
DB_USER=your_username
DB_PASSWORD=your_password
```

### PostgreSQL

```env
DB_TYPE=postgresql
DB_HOST=localhost
DB_PORT=5432
DB_NAME=your_database
DB_USER=your_username
DB_PASSWORD=your_password
```

`postgres` is accepted as an alias for `postgresql`.

### SQLite

```env
DB_TYPE=sqlite
SQLITE_PATH=./database.db
```

`SQLITE_PATH` may be absolute or relative to the directory where you run the generator.

## Generate an API

```bash
python generate.py
```

That script runs ORM mode and writes the project to `generated_api/`.

```python
from fast_schemify import FastSchemify

generate = FastSchemify(type="orm", output="generated_api")
generate.run()
```

`type` is `orm` (default) or `query`. `output` is the directory that receives the project. If that directory already exists, it is replaced.

Raw SQL mode writes parameterized queries instead of SQLAlchemy models:

```python
generate = FastSchemify(type="query", output="generated_api_query")
generate.run()
```

## Run the generated API

```bash
cd generated_api
pip install -r requirements.txt
python app.py
```

| URL | Purpose |
| --- | --- |
| http://localhost:8000 | Service info |
| http://localhost:8000/docs | Swagger UI |
| http://localhost:8000/redoc | ReDoc |
| http://localhost:8000/health | Health check |
| http://localhost:8000/openapi.json | OpenAPI schema |

The generator copies your `.env` into the output directory when one exists. Otherwise it writes a `.env` from the settings it just used. A `.env.example` is always written.

## Generated layout

Names below follow your table names. `students` is only an example.

```text
generated_api/
├── app.py
├── requirements.txt
├── .env
├── .env.example
├── README.md
└── app/
    ├── main.py
    ├── core/
    │   └── config.py
    ├── models/
    │   ├── database.py
    │   └── students.py
    ├── schemas/
    │   └── students.py
    ├── services/
    │   └── students_service.py
    └── api/
        └── v1/
            └── endpoints/
                └── students.py
```

ORM mode writes one SQLAlchemy model per table. Query mode writes a shared database connection module and puts SQL in the service layer.

## Endpoints

Every table receives the same routes. `{table}` is the table name.

| Method | Path | Action |
| --- | --- | --- |
| `GET` | `/api/v1/{table}/` | List rows |
| `GET` | `/api/v1/{table}/{id}` | Read one row by primary key |
| `POST` | `/api/v1/{table}/` | Insert a row |
| `PUT` | `/api/v1/{table}/{id}` | Update with the update schema |
| `PATCH` | `/api/v1/{table}/{id}` | Update with a partial JSON body |
| `DELETE` | `/api/v1/{table}/{id}` | Delete a row |
| `GET` | `/api/v1/{table}/count/total` | Return `{"count": n}` |

List routes accept:

| Query parameter | Meaning |
| --- | --- |
| `skip` | Rows to skip. Default `0`. |
| `limit` | Page size. Default `100`, maximum `1000`. |
| `sort_by` | Column to sort by. |
| `order` | `asc` or `desc`. Default `asc`. |
| any other column name | Exact-match filter. Unknown columns are ignored. |

Multiple filters are combined with `AND`.

```bash
curl "http://localhost:8000/api/v1/courses/?teacher_id=1&limit=10&sort_by=course_name&order=asc"

curl -X POST "http://localhost:8000/api/v1/users/" \
  -H "Content-Type: application/json" \
  -d '{"name": "John Doe", "email": "john@example.com"}'
```

Filters compare equal values. Range queries and `LIKE` are not generated. Add those in the generated service if you need them.

## How generation works

1. Open the database named in `.env` and run a connection check.
2. Inspect every table with SQLAlchemy: columns, primary keys, and foreign keys.
3. Map column types to SQLAlchemy columns and Pydantic fields.
4. Write models, schemas, services, and routers.
5. Write `app/main.py`, `requirements.txt`, `.env`, and a short README inside the output directory.

Primary keys are omitted from create bodies. Update bodies make every non-key column optional. Integer primary keys are marked autoincrement in ORM models.

## Project layout

| Path | Role |
| --- | --- |
| `generate.py` | Example entry point |
| `fast_schemify.py` | Connects, discovers schema, and writes the project |
| `config.py` | Settings loaded from `.env` |
| `database/connections.py` | MySQL, PostgreSQL, and SQLite connections |
| `database/schema_discovery.py` | Table and column inspection |

## Contributing

1. Fork the repository.
2. Create a branch: `git checkout -b feature/your-change`
3. Commit your change.
4. Open a pull request against [FastSchemify](https://github.com/mulukenmenberu/FastSchemify).

Open an issue before a large change so the approach can be agreed first.

## License

MIT. See [LICENSE](LICENSE).

## Acknowledgments

- [FastAPI](https://fastapi.tiangolo.com/)
- [SQLAlchemy](https://www.sqlalchemy.org/)
- [Pydantic](https://docs.pydantic.dev/)
