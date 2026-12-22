-- The rules table holds fallback chains and restrictions, so the table and the column that held them go.
-- Whatever is still in them was set by an administrator, and only the administrator can write it as KDL.
DO $$
DECLARE
    lost text := '';
BEGIN
    IF to_regclass('fallbacks') IS NOT NULL THEN
        -- A program of the earlier version could add a chain between the look and the drop.
        LOCK TABLE fallbacks;
        IF EXISTS (SELECT FROM fallbacks) THEN
            lost := lost || ' The fallback chains in the table fallbacks would be deleted. Read them with "SELECT * FROM fallbacks", then run "DROP TABLE fallbacks".';
        END IF;
    END IF;
    IF EXISTS (SELECT FROM pg_attribute WHERE attrelid = to_regclass('keys') AND attname = 'restrictions' AND NOT attisdropped) THEN
        IF EXISTS (SELECT FROM keys WHERE restrictions <> '{}') THEN
            lost := lost || ' The restrictions of keys in the column keys.restrictions would be deleted, and those keys would be unrestricted until you give them rules with PUT /api/keys/{id}/rules. Read them with "SELECT id, name, restrictions FROM keys WHERE restrictions <> ''{}''", then run "ALTER TABLE keys DROP COLUMN restrictions".';
        END IF;
    END IF;
    IF lost <> '' THEN
        RAISE EXCEPTION 'The database was not changed.% Then start again, and put them back as KDL with PUT /api/rules.', lost;
    END IF;
END $$;

DROP TABLE IF EXISTS fallbacks;
ALTER TABLE keys DROP COLUMN IF EXISTS restrictions;
