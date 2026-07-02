-- Run by the owner against the pharmacy DB (assumes Prisma's default camelCase column names).
-- Never export purchasePrice or gstPct.
\copy (SELECT id, name, composition, brand, "dosageForm", strength, "sellingPrice", "drugSchedule", "prescriptionRequired", stock FROM "Product" WHERE status = 'ACTIVE' AND "deletedAt" IS NULL) TO 'data/catalog.csv' CSV HEADER
