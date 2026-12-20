module ReaderTest exposing (suite)

import Expect
import Json.Encode as E
import Reader exposing (Effect(..), Msg(..), Phase(..), Sample(..), Source(..), init, reply, update)
import Test exposing (Test, describe, test)


suite : Test
suite =
    let
        preview : Reader.Preview
        preview =
            { name = "opinion", image = "data:image/png;base64,YQ==", pages = 2 }

        reading : Reader.Model
        reading =
            { init | phase = Reading preview }

        done : Reader.Model
        done =
            Tuple.first (update (Recognized 0 "one") reading)
    in
    describe "Browser OCR"
        [ test "a page and a line select different engine modes" <|
            \_ ->
                update (Choose (Example Ticket)) done
                    |> Expect.equal ( { init | id = 1, source = Example Ticket, line = True }, Open True )
        , test "a canceled request cannot overwrite the next file" <|
            \_ ->
                let
                    ( next, _ ) =
                        update (Choose Upload) (Tuple.first (update Stop reading))
                in
                update (Recognized 0 "old") next |> Expect.equal ( next, None )
        , test "stale failures cannot clear a new response" <|
            \_ -> update (Problem 40 "old") done |> Expect.equal ( done, None )
        , test "a new page clears the previous export" <|
            \_ -> update (Export False) (Tuple.first (update (Go 2) done)) |> Tuple.second |> Expect.equal None
        , test "batch advances once and preserves page boundaries" <|
            \_ ->
                let
                    ( first, _ ) =
                        update ReadAll done

                    ( second, _ ) =
                        update (Recognized first.id "one") { first | phase = Reading preview }

                    ( end, _ ) =
                        update (Recognized second.id "two") { second | phase = Reading preview }
                in
                ( second.page, end.phase ) |> Expect.equal ( 2, Finished preview "Page 1\n\none\n\nPage 2\n\ntwo" )
        , test "malformed preview, invalid page count or missing text fails" <|
            \_ ->
                [ E.null
                , E.string "message"
                , E.object [ ( "kind", E.string "text" ), ( "id", E.int 1 ) ]
                , E.object [ ( "kind", E.string "preview" ), ( "id", E.int 1 ), ( "image", E.string preview.image ), ( "name", E.string "file" ), ( "pages", E.int 0 ) ]
                , E.object [ ( "kind", E.string "text" ), ( "id", E.int 1 ), ( "text", E.bool False ) ]
                ]
                    |> List.map reply
                    |> Expect.equal (List.repeat 5 Invalid)
        , test "text reply keeps Unicode and page token" <|
            \_ -> E.object [ ( "kind", E.string "text" ), ( "id", E.int 37 ), ( "text", E.string "Zürich" ) ] |> reply |> Expect.equal (Recognized 37 "Zürich")
        ]
